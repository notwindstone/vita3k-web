// SPDX-License-Identifier: GPL-2.0-or-later
// Browser-only consumer of the production renderer command ABI. No GL/Vulkan.
//
// Each GXM command list (one scene) becomes one GXS2 stream for
// browser/web/gxm_scene.js: pass begin/end, draws with their fixed-function
// state, and the vertex/index/uniform/texture bytes the draws reference, all
// copied at submission so the guest may reuse its buffers immediately. The
// stream is submitted in order, suspending on queue back-pressure without
// discarding its data: render targets live on the GPU, sampled
// when a texture covers their texels, and are presented from there.
// Command-list completion (notifications, sync objects) is published as soon
// as the scene is accepted into the batch. Opt-in surface sync (VITA3K_SURFACE_SYNC=1, like
// desktop's disable-surface-sync=false) also reads each rendered target back
// into guest memory first, suspending the guest until the copy arrives.
#include "gxm_webgpu_bridge.h"
#include "gxm_webgpu_program.h"
#include <display/state.h>
#include <display/host_vblank.h>
#include <emuenv/state.h>
#include <gxm/functions.h>
#include <gxm/state.h>
#include <kernel/state.h>
#include <mem/functions.h>
#include <renderer/functions.h>
#include <renderer/pvrt-dec.h>
#include <renderer/state.h>
#include <util/align.h>
#include <emscripten.h>
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
#include "thread_bridge.h"
#include <emscripten/threading.h>
namespace renderer {
// Waits until every queued command list has been consumed (scene thread).
// Never call it while holding GXM_GUARD: the scene thread takes it per list.
void drain_scene_queue(EmuEnvState &env);
void release_scene_slots();
}
#endif
#define XXH_INLINE_ALL
#include <xxhash.h>
#include <fmt/format.h>
#include <algorithm>
#include <memory>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <condition_variable>
#include <deque>
#include <unordered_map>
#include <vector>

#ifdef __EMSCRIPTEN_SHARED_MEMORY__
using browser::web_gxm_init;
static int web_gxm_terminate() { return browser::scene_barrier_call("gxm-terminate"); }
static int web_gxm_register_program(uint32_t id, const void *gxp, uint32_t size, int fragment) {
    return browser::coordinator_call("gxm-program", {id, reinterpret_cast<uintptr_t>(gxp), size, uint64_t(fragment)});
}
static int web_gxm_wait_capacity() { return browser::scene_barrier_call("gxm-capacity"); }
static int web_gxm_sync_surface(uint32_t address, uint8_t *dest, uint32_t width, uint32_t height, uint32_t pixel_bytes) {
    return browser::scene_barrier_call("gxm-read", {address, reinterpret_cast<uintptr_t>(dest), width, height, pixel_bytes});
}
static int web_gxm_present(uint32_t address, uint32_t *wait_us) {
    return browser::scene_barrier_call("gxm-present", {address, reinterpret_cast<uintptr_t>(wait_us)});
}
#else
// Device and GXP compiler: once, at sceGxmInitialize (the calling guest thread
// may suspend). Benchmark-only VITA3K_NULL_GPU (see host_abi.js) keeps every
// scene call a no-op so the CPU path runs under Node.
EM_ASYNC_JS(int, web_gxm_init, (uint32_t protocol), {
    if (Module['vita3kNullGpu']) return 0;
    try {
        const scene = await import(new URL('gxm_scene.js', globalThis.location.href).href);
        const base = globalThis.location.href;
        await scene.init({
            submissionProtocol: protocol,
            titleId: Module['vita3kTitleId'],
            compilerURL: new URL('shaders/gxp_compiler.mjs', base).href,
            nagaURL: new URL('shaders/naga.wasm', base).href,
            wasiShimURL: new URL('shaders/wasi/index.js', base).href,
            logger: message => err(message),
        });
        Module['vita3kGxm'] = scene;
        if (globalThis.vita3kGxmReady) await globalThis.vita3kGxmReady(scene);
        return 0;
    } catch (error) {
        err('[vita3k-web] GXM WebGPU initialization failed: ' + (error.stack || error));
        return -1;
    }
});
EM_ASYNC_JS(int, web_gxm_terminate, (), {
    try {
        if (Module['vita3kGxm']) await Module['vita3kGxm'].terminate();
        return 0;
    } catch (error) {
        err('[vita3k-web] GXM termination failed: ' + (error.stack || error));
        return -1;
    }
});
// GXP -> WGSL for one program, the first time a draw uses it.
EM_ASYNC_JS(int, web_gxm_register_program, (uint32_t id, const void *gxp, uint32_t size, int fragment), {
    const scene = Module['vita3kGxm'];
    if (!scene) return 0;
    try {
        await scene.registerProgram(id, Module['vita3kHostBytes'](gxp, size).slice(), fragment !== 0);
        return 0;
    } catch (error) {
        err('[vita3k-web] GXP program ' + id + ' translation failed: ' + (error.stack || error));
        return -1;
    }
});
EM_JS(int, web_gxm_submit_direct, (const uint32_t *words, uint32_t count, const uint8_t *buf, uint32_t buf_size,
    const uint8_t *tex, uint32_t tex_size, int prepared), {
    const scene = Module['vita3kGxm'];
    if (!scene) return 0;
    try {
        const offset = Module['vita3kHostOffset'](words, count * 4);
        const stream = new Uint32Array(wasmMemory.buffer, offset, count);
        if (!prepared) {
            const pending = scene.prepareScenePipelines(stream);
            if (pending) {
                Module['vita3kPipelineWait'] = pending;
                return 1;
            }
        }
        return scene.trySubmitScene(stream,
            Module['vita3kHostBytes'](buf, buf_size), Module['vita3kHostBytes'](tex, tex_size), true) ? 0 : 1;
    } catch (error) {
        err('[vita3k-web] GXM scene submission failed: ' + (error.stack || error));
        return -1;
    }
});

// Suspend only for a pipeline miss or a full queue.
// Asyncify preserves the producer's stack and stream; the Worker event loop
// can process input and GPU completion while guest execution is suspended.
EM_ASYNC_JS(int, web_gxm_wait_capacity, (), {
    try {
        const pending = Module['vita3kPipelineWait'];
        if (pending) {
            Module['vita3kPipelineWait'] = null;
            await pending;
        }
        await Module['vita3kGxm'].waitForCapacity();
        return 0;
    } catch (error) {
        err('[vita3k-web] GXM queue wait failed: ' + (error.stack || error));
        return -1;
    }
});

// Surface sync: copies the render target at `address`, box-filtered to its
// guest size, as tight rows of guest texels into the host buffer `dest`
// (the caller stores them in the surface's layout). The guest thread
// suspends until the GPU copy is mapped.
EM_ASYNC_JS(int, web_gxm_sync_surface, (uint32_t address, uint8_t *dest, uint32_t width, uint32_t height,
    uint32_t pixel_bytes), {
    const scene = Module['vita3kGxm'];
    if (!scene) return 0;
    try {
        await scene.readTarget(address >>> 0, width, height, pixel_bytes, (mapped, bytesPerRow) => {
            const row = width * pixel_bytes;
            const rows = Module['vita3kHostBytes'](dest, height * row);
            for (let y = 0; y < height; ++y)
                rows.set(mapped.subarray(y * bytesPerRow, y * bytesPerRow + row), y * row);
        });
        return 0;
    } catch (error) {
        err('[vita3k-web] GXM surface sync of ' + (address >>> 0).toString(16) + ' failed: ' + (error.stack || error));
        return -1;
    }
});

// Presents the GPU render target at `address` (1), reports no target (0),
// needs queue capacity (2), or fails (-1). Frames go to the Worker's page hook;
// pixels are read back only
// every Module.VITA3K_FRAME_READBACK frames (0 = never; default every frame
// when the page attached no canvas, else never).
EM_JS(int, web_gxm_present_direct, (uint32_t address), {
    const scene = Module['vita3kGxm'];
    if (!scene) return 0;
    const configured = Module['VITA3K_FRAME_READBACK'];
    const every = configured !== undefined ? Number(configured) : (globalThis.vita3kHasCanvas ? 0 : 1);
    try {
        const result = scene.presentTarget(address >>> 0, (generation, width, height, pixels) => {
            if (globalThis.vita3kWebOnGpuFrame) globalThis.vita3kWebOnGpuFrame(generation, width, height, pixels);
        }, every);
        return result === null ? 2 : result ? 1 : 0;
    } catch (error) {
        err('[vita3k-web] GXM presentation failed: ' + (error.stack || error));
        return -1;
    }
});

static int web_gxm_present(uint32_t address, uint32_t *) {
    return web_gxm_present_direct(address);
}
#endif

// Benchmark survey (VITA3K_GXM_SURVEY=1 with VITA3K_NULL_GPU=1): a command the
// consumer cannot represent is counted and skipped instead of failing the
// guest thread, so one Node run lists every GXM feature a title needs.
EM_JS(int, web_gxm_survey_enabled, (), {
    return (Module['vita3kNullGpu'] && (Module['VITA3K_GXM_SURVEY'] === '1'
        || (typeof process !== 'undefined' && process.env?.VITA3K_GXM_SURVEY === '1'))) ? 1 : 0;
});

namespace {
std::atomic<bool> gxm_failed{false};
// A thread woken by failed termination may reacquire the lock after WebState is gone.
std::mutex notification_mutex;
std::condition_variable notification_ready;
std::atomic<void (*)()> gxm_failure_callback{nullptr};
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
std::recursive_mutex gxm_mutex;
// The coordinator cannot take gxm_mutex while a submitter waits for it.
std::mutex session_mutex;
std::atomic<uint32_t> active_session_gen{};
EmuEnvState *active_env = nullptr;
bool ring_registered = false;
#define GXM_GUARD const std::lock_guard<std::recursive_mutex> gxm_guard(gxm_mutex)
// Scene thread (threaded build): submit_command_list queues the list and a
// renderer thread consumes it, as desktop Vita3K does. VITA3K_ASYNC_SCENES=0
// consumes inline on the submitting thread instead.
bool async_scenes() {
    static const bool enabled = [] {
        const char *value = std::getenv("VITA3K_ASYNC_SCENES");
        return !(value && std::strcmp(value, "0") == 0);
    }();
    return enabled;
}
// Command statuses (send_single_command with wait, finish) are written by the
// scene thread under this lock; wait_for_status sleeps on it.
std::mutex status_mutex;
std::condition_variable status_changed;
void set_status(int *status, int value) {
    {
        const std::lock_guard<std::mutex> lock(status_mutex);
        *status = value;
    }
    status_changed.notify_all();
}
#else
#define GXM_GUARD
void set_status(int *status, int value) { *status = value; }
#endif
// Cumulative diagnostics only. Presentation and the scene thread can update
// these while the launcher reads them, without synchronizing renderer state.
struct Timing {
    using Counter = std::atomic<uint64_t>;
    Counter build_us{}, decode_us{}, submit_us{}, sync_us{}, queue_wait_us{};
    Counter decodes{}, hashes{}, clean{}, untracked{}, syncs{};
    Counter vb_bytes{}, converted_vb_bytes{}, ib_bytes{}, tex_bytes{}, uniform_bytes{};
    Counter read_targets{}, msaa_down_passes{}, transient_depth_passes{}, persistent_depth_passes{};
};
static void add_elapsed(Timing::Counter &counter, double started) {
    counter.fetch_add(uint64_t((emscripten_get_now() - started) * 1000.0 + 0.5), std::memory_order_relaxed);
}
// Only guest surfaces at least as large as the display opt into higher
// internal resolution. Smaller intermediate surfaces (blur and bloom
// chains) stay at guest resolution: titles sample them with offsets of one
// guest texel, which upscaled would skip rows (Limbo's blur atlas streaks).
// gxm_scene.js scales the GPU resources; shaders divide gl_FragCoord by the
// surface's scale (res_multiplier).
uint32_t resolution_scale() {
    static const uint32_t scale = [] {
        const char *value = std::getenv("VITA3K_RESOLUTION_SCALE");
        const unsigned long parsed = value ? std::strtoul(value, nullptr, 10) : 1;
        return static_cast<uint32_t>(parsed >= 1 && parsed <= 4 ? parsed : 1);
    }();
    return scale;
}
uint32_t surface_scale(uint32_t width, uint32_t height, uint32_t downscale) {
    if (width < 960 || height < 544)
        return 1;
    // The pre-filter render also has to fit WebGPU's default texture limit.
    constexpr uint32_t max_texture_size = 8192;
    return std::min(resolution_scale(), max_texture_size / downscale / std::max(width, height));
}
// VITA3K_SURFACE_SYNC=1: every scene that drew into a color surface reads the
// target back into guest memory before its completions are published, for
// titles that read rendered pixels with the CPU. Off by default: each sync
// stalls the guest on a GPU round trip.
bool surface_sync() {
    static const bool enabled = [] {
        const char *value = std::getenv("VITA3K_SURFACE_SYNC");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
// VITA3K_GXM_TRACE=N (worker ?gxmTrace=N): after N presented frames, print
// the next passes, draws, texture binds and presents (a few hundred lines)
// to see where a frame's pixels come from.
static std::atomic<uint32_t> trace_presents{0};
static std::atomic<int> trace_budget{[] { const char *v = std::getenv("VITA3K_GXM_TRACE_LINES"); return v ? std::atoi(v) : 600; }()};
static bool gxm_tracing() {
    static const long after = [] {
        const char *value = std::getenv("VITA3K_GXM_TRACE");
        return value ? std::strtol(value, nullptr, 10) : -1L;
    }();
    return after >= 0 && trace_presents.load(std::memory_order_relaxed) >= static_cast<unsigned long>(after)
        && trace_budget.load(std::memory_order_relaxed) > 0;
}
#define GXM_TRACE(...) do { if (gxm_tracing() && trace_budget.fetch_sub(1, std::memory_order_relaxed) > 0) \
    std::printf("[gxm-trace] " __VA_ARGS__); } while (0)
// Hash even clean textures to detect writes the tracker missed.
bool texture_verify() {
    static const bool enabled = std::getenv("VITA3K_TEXTURE_VERIFY") != nullptr;
    return enabled;
}
Timing &timing() {
    static Timing t;
    return t;
}
enum class Geometry { Direct, Converted, Index };
struct GeometryStats {
    std::unordered_map<uint64_t, uint32_t> seen;
    Timing::Counter total{}, clean{};
};
using GeometryCounters = std::array<GeometryStats, 3>;
// Only the scene producer accesses the maps. The timer may report the
// atomic byte counts concurrently with initialization or a new session.
GeometryCounters *geometry_counters() {
    static GeometryCounters *const counters = []() -> GeometryCounters * {
        const char *option = std::getenv("VITA3K_GEOM_STATS");
        if (!option || std::strcmp(option, "1") != 0) return nullptr;
        static GeometryCounters enabled;
        return &enabled;
    }();
    return counters;
}
GeometryCounters *geometry_stats = nullptr;

bool survey_mode() {
    static const bool enabled = web_gxm_survey_enabled() != 0;
    return enabled;
}
std::map<std::string, uint64_t> &survey_counts() {
    static std::map<std::string, uint64_t> counts;
    return counts;
}
[[noreturn]] void unsupported(const char *what) {
    throw std::runtime_error(std::string("WebGPU GXM unsupported: ") + what);
}
// A draw the consumer cannot represent yet is skipped and reported once per
// reason (the scene and the guest thread continue), like the desktop backends.
// Out of line with a C string: the draw path then holds no std::string whose
// cleanup would route its calls through invoke_* wrappers.
[[gnu::noinline]] void skip_draw(const char *why, const char *detail = "") {
    static std::string reason;
    reason.assign(why).append(detail);
    auto &count = survey_counts()[reason];
    if (count++ == 0)
        std::printf("[gxm-skip] %s%s\n", why, detail);
}

// --- Surfaces in guest memory ---------------------------------------------------
// Where a color surface's texels live in guest memory. Rendering on the GPU
// is layout-independent; everything that touches guest memory (surface sync,
// textures aliasing a target, transfers) addresses texels through this.
enum class Layout : uint32_t { Linear, Tiled, Swizzled };
struct SurfaceGeometry {
    uint32_t width = 0, height = 0, stride_px = 0, pixel_bytes = 0;
    Layout layout = Layout::Linear;
    // Tiled: 32x32-texel tiles of 1024 contiguous texels, tile rows
    // stride_px / 32 tiles wide (renderer/src/transfer.cpp compute_offset).
    // Swizzled: Morton order over the power-of-two surface (encode_morton).
    uint64_t texel_index(uint32_t x, uint32_t y) const {
        switch (layout) {
        case Layout::Tiled:
            return (uint64_t((y >> 5) * (stride_px >> 5) + (x >> 5)) << 10) | ((y & 31) << 5) | (x & 31);
        case Layout::Swizzled:
            return renderer::texture::encode_morton(uint16_t(x), uint16_t(y), uint16_t(width), uint16_t(height));
        default:
            return uint64_t(y) * stride_px + x;
        }
    }
    uint64_t byte_offset(uint32_t x, uint32_t y) const { return texel_index(x, y) * pixel_bytes; }
    // Bytes from the surface base to the end of its last texel.
    uint64_t footprint() const {
        switch (layout) {
        case Layout::Tiled: return uint64_t((height + 31) >> 5) * (stride_px >> 5) * 1024 * pixel_bytes;
        case Layout::Swizzled: return uint64_t(width) * height * pixel_bytes;
        default: return (uint64_t(height) - 1) * stride_px * pixel_bytes + uint64_t(width) * pixel_bytes;
        }
    }
    // Texel of a byte offset inside the footprint; false for padding (a
    // stride gap, tile texels past the width or height).
    bool texel_at(uint64_t offset, uint32_t &x, uint32_t &y) const {
        if (offset % pixel_bytes)
            return false;
        const uint64_t index = offset / pixel_bytes;
        switch (layout) {
        case Layout::Tiled: {
            const uint64_t tile = index >> 10, row_tiles = stride_px >> 5;
            if (!row_tiles) return false;
            x = uint32_t((tile % row_tiles) * 32 + (index & 31));
            y = uint32_t((tile / row_tiles) * 32 + ((index >> 5) & 31));
            break;
        }
        case Layout::Swizzled: {
            // As renderer/src/texture/format.cpp swizzled_texture_to_linear_texture.
            const uint32_t min = std::min(width, height), k = std::bit_width(min) - 1;
            x = renderer::texture::decode_morton2_x(uint32_t(index)) & (min - 1);
            y = renderer::texture::decode_morton2_y(uint32_t(index)) & (min - 1);
            const uint32_t upper = uint32_t(index >> (2 * k)) << k;
            (width >= height ? x : y) |= upper;
            break;
        }
        default:
            x = uint32_t(index % stride_px);
            y = uint32_t(index / stride_px);
            break;
        }
        return x < width && y < height;
    }
};
// Texture binding for one unit: id (bit 31 = render-target alias, whose low
// bits are the guest address / 4) plus sampler words, emitting an upload
// when the guest bytes changed since the last check.
struct BoundTexture {
    uint32_t id = 0;
    uint32_t min = 0, mag = 0, mip = 0, u = 0, v = 0, lod_max = 0;
};
struct TextureUnit {
    bool bound = false;
    SceGxmTexture texture{};
    BoundTexture resolved{};
    uint64_t pass = 0;
    uint32_t epoch = 0;
};

struct UniformBlock {
    uint32_t offset = 0;
    size_t size = 0;
    uint64_t serial = 0;
    bool dirty = true;
};

struct WebContext final : renderer::Context {
    browser::WebGPUVertexProgramData *vertex = nullptr;
    browser::WebGPUFragmentProgramData *fragment = nullptr;
    ~WebContext() override {
        if (vertex) vertex->release();
        if (fragment) fragment->release();
    }

    bool has_surface = false;
    bool has_viewport = false;
    std::array<float, 6> viewport{};  // xOffset, yOffset, zOffset, xScale, yScale, zScale
    std::array<std::vector<uint8_t>, 2> uniforms;
    std::array<UniformBlock, 2> info_blocks, uniform_blocks;
    std::array<TextureUnit, 16> fragment_textures{};
    std::array<TextureUnit, 16> vertex_textures{};
    SceGxmDepthStencilSurface depth{};
    bool has_depth_surface = false;
    // The open scene's pixel spaces (renderer/src/state_set.cpp viewport and
    // region_clip): guest coordinates times `samples` and surface texels
    // times `downscale` both give render pixels. MSAA with downscale
    // resolves directly at guest size, as in the Vulkan backend.
    SurfaceGeometry geometry;
    uint32_t samples = 1, downscale = 1, internal_scale = 1;
    std::array<uint32_t, 4> region_clip{}; // guest x_min, x_max, y_min, y_max
};

struct WebState final : renderer::State {
    EmuEnvState &env;
    explicit WebState(EmuEnvState &env) : env(env) {
        current_backend = renderer::Backend::WebGPU;
        context = nullptr; res_multiplier = 1; disable_surface_sync = !surface_sync();
        should_display = false; stretch_the_display_area = false;
        fullscreen_hd_res_pixel_perfect = false;
    }
    bool init() override { return true; }
    void late_init(const Config &, std::string_view, MemState &) override {}
    renderer::TextureCache *get_texture_cache() override { return nullptr; }
    void render_frame(DisplayState &, const GxmState &, MemState &) override { unsupported("native presentation"); }
    void swap_window() override { unsupported("native window"); }
    std::vector<uint32_t> dump_frame(DisplayState &, uint32_t &, uint32_t &) override { unsupported("native screenshot"); }
    int get_supported_filters() override { return 0; }
    void set_screen_filter(const std::string_view &) override { unsupported("screen filter"); }
    int get_max_anisotropic_filtering() override { return 1; }
    void set_anisotropic_filtering(int n) override { if (n != 1) unsupported("anisotropy"); }
    int get_max_2d_texture_width() override { return 4096; }
    std::string_view get_gpu_name() override { return "WebGPU"; }
    void precompile_shader(const renderer::ShadersHash &) override { unsupported("native shader cache"); }
    void preclose_action() override {}
};
} // namespace

namespace renderer {
static void reset_gxm_registry();
}

namespace browser {
bool WebGPUVertexProgramData::prepare(const SceGxmVertexProgram &vp, const SceGxmProgram &gxp) {
    constexpr uint32_t max_vertex_buffer_array_stride = 2048;
    if (vp.streams.size() > vertex_extent.size())
        return false;
    save_gxp(gxp);
    std::copy(vp.streams.begin(), vp.streams.end(), streams.begin());
    uses_vertex_id = gxp.program_flags & SCE_GXM_PROGRAM_FLAG_INDEX_USED;
    uint32_t required_locations = 0, seen_locations = 0;
    // The compiler flattens raw arrays into lanes, then splits them across
    // locations above four. Each prepared attribute supplies one location.
    for (uint32_t i = 0; i < gxp.parameter_count; ++i) {
        const auto &param = gxp.program_parameters()[i];
        if (param.category != SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE)
            continue;
        if (param.semantic == SCE_GXM_PARAMETER_SEMANTIC_INDEX || param.semantic == SCE_GXM_PARAMETER_SEMANTIC_INSTANCE) {
            uses_vertex_id |= param.semantic == SCE_GXM_PARAMETER_SEMANTIC_INDEX;
            attribute_infos.erase(param.resource_index);
            continue;
        }
        // The shader compiler assigns locations in declaration order. The
        // parameter's resource index is a guest register, not its location.
        const auto info = attribute_infos.find(param.resource_index);
        if (info == attribute_infos.end() || info->second.location >= attributes.size())
            return false;
        const uint32_t location_bit = 1u << info->second.location;
        if (required_locations & location_bit)
            return false;
        required_locations |= location_bit;
        if (param.array_size != 1) {
            // Typed arrays consume a location per element. The register
            // mapping can supply only the first one.
            if (!info->second.regformat)
                return false;
            auto &lanes = info->second.component_count;
            if (!lanes || !param.array_size || param.array_size > 4u / lanes)
                return false;
            lanes *= param.array_size;
        }
    }
    for (auto a : vp.attributes) {
        const auto info = attribute_infos.find(a.regIndex);
        if (info == attribute_infos.end())
            continue;
        if (a.format > SCE_GXM_ATTRIBUTE_FORMAT_UNTYPED || a.streamIndex >= vp.streams.size()
            || attribute_count == attributes.size())
            return false;
        const auto &input = info->second;
        if (input.location >= attributes.size() || (seen_locations & (1u << input.location)))
            return false;
        seen_locations |= 1u << input.location;
        uint32_t expanded;
        switch (input.gxm_type) {
        case SCE_GXM_PARAMETER_TYPE_F32:
        case SCE_GXM_PARAMETER_TYPE_F16:
        case SCE_GXM_PARAMETER_TYPE_C10:
            expanded = SCE_GXM_ATTRIBUTE_FORMAT_F32;
            break;
        case SCE_GXM_PARAMETER_TYPE_U8:
        case SCE_GXM_PARAMETER_TYPE_U16:
        case SCE_GXM_PARAMETER_TYPE_U32:
            expanded = uint32_format;
            break;
        case SCE_GXM_PARAMETER_TYPE_S8:
        case SCE_GXM_PARAMETER_TYPE_S16:
        case SCE_GXM_PARAMETER_TYPE_S32:
            expanded = sint32_format;
            break;
        default:
            return false;
        }
        // Raw descriptors can count packed words. The shader consumes
        // unsigned lanes of its own width, including half-float bit patterns.
        if (input.regformat) {
            expanded = uint32_format;
            a.componentCount = input.component_count;
            switch (input.gxm_type) {
            case SCE_GXM_PARAMETER_TYPE_C10:
                a.componentCount = (a.componentCount * 10 + 7) / 8;
                [[fallthrough]];
            case SCE_GXM_PARAMETER_TYPE_U8:
            case SCE_GXM_PARAMETER_TYPE_S8:
                a.format = SCE_GXM_ATTRIBUTE_FORMAT_U8;
                break;
            case SCE_GXM_PARAMETER_TYPE_F16:
            case SCE_GXM_PARAMETER_TYPE_U16:
            case SCE_GXM_PARAMETER_TYPE_S16:
                a.format = SCE_GXM_ATTRIBUTE_FORMAT_U16;
                break;
            default:
                a.format = SCE_GXM_ATTRIBUTE_FORMAT_UNTYPED;
                break;
            }
        }
        if (!a.componentCount || a.componentCount > 4)
            return false;
        const bool integer = expanded != SCE_GXM_ATTRIBUTE_FORMAT_F32;
        const bool untyped = a.format == SCE_GXM_ATTRIBUTE_FORMAT_UNTYPED;
        const bool scaled = a.format <= SCE_GXM_ATTRIBUTE_FORMAT_S16;
        const bool signed_source = a.format == SCE_GXM_ATTRIBUTE_FORMAT_S8 || a.format == SCE_GXM_ATTRIBUTE_FORMAT_S16;
        if (integer && !untyped && (!scaled || signed_source != (expanded == sint32_format)))
            return false;
        if (!integer && untyped)
            return false;
        const uint32_t stride = vp.streams[a.streamIndex].stride;
        const uint32_t size = a.componentCount * gxm::attribute_format_size(a.format);
        const uint32_t end = a.offset + size;
        // GXM permits scaled integers, packed strides and fetches into the next vertex.
        const bool convert = (scaled && !integer)
            || (a.format <= SCE_GXM_ATTRIBUTE_FORMAT_F16 && a.componentCount != 2 && a.componentCount != 4)
            || stride % 4 || a.offset % std::min(size, 4u)
            || stride > max_vertex_buffer_array_stride || end > (stride ? stride : max_vertex_buffer_array_stride);
        const uint32_t output = convert || untyped ? expanded : uint32_t(a.format);
        attributes[attribute_count++] = {input.location, a.streamIndex, a.offset, a.format, a.componentCount,
            output, convert, 0, stride ? a.componentCount * 4u : 0u};
        used_streams |= 1u << a.streamIndex;
        if (!convert) {
            direct_streams |= 1u << a.streamIndex;
            auto &direct = direct_ranges[a.streamIndex];
            direct.begin = std::min(direct.begin, align_down(uint32_t(a.offset), 4u));
            direct.end = std::max(direct.end, end);
        }
        auto &extent = vertex_extent[a.streamIndex];
        extent = std::max(extent, end);
        if (stride)
            max_contiguous_index = std::min(max_contiguous_index, (stream_limit - end) / stride);
    }
    if ((seen_locations & required_locations) != required_locations)
        return false;
    // Direct streams are emitted in bit order, followed by one buffer per conversion.
    slot_count = std::popcount(direct_streams);
    for (uint32_t i = 0; i < attribute_count; ++i) {
        auto &attr = attributes[i];
        if (!attr.needs_conversion)
            attr.offset -= direct_ranges[attr.stream].begin;
        attr.slot = attr.needs_conversion ? slot_count++
            : std::popcount(direct_streams & ((1u << attr.stream) - 1));
    }
    return true;
}

void WebGPUVertexProgramData::Attribute::convert(uint8_t *dest, const uint8_t *source, uint32_t stride, uint32_t size) const {
    const uint32_t element = gxm::attribute_format_size(static_cast<SceGxmAttributeFormat>(format));
    const uint32_t count = size / (components * 4);
    for (uint32_t v = 0; v < count; ++v) {
        const auto *vertex = source + v * stride;
        for (uint32_t c = 0; c < components; ++c, dest += 4) {
            const auto *e = vertex + c * element;
            if (element == 4) {
                std::memcpy(dest, e, 4);
                continue;
            }
            uint16_t h = 0;
            if (element == 2) std::memcpy(&h, e, 2);
            if (output_format == uint32_format) {
                const uint32_t value = element == 1 ? e[0] : h;
                std::memcpy(dest, &value, 4);
                continue;
            }
            if (output_format == sint32_format) {
                const int32_t value = element == 1 ? int8_t(e[0]) : int16_t(h);
                std::memcpy(dest, &value, 4);
                continue;
            }
            float value;
            switch (format) {
            case SCE_GXM_ATTRIBUTE_FORMAT_U8: value = float(e[0]); break;
            case SCE_GXM_ATTRIBUTE_FORMAT_S8: value = float(int8_t(e[0])); break;
            case SCE_GXM_ATTRIBUTE_FORMAT_U16: value = float(h); break;
            case SCE_GXM_ATTRIBUTE_FORMAT_S16: value = float(int16_t(h)); break;
            case SCE_GXM_ATTRIBUTE_FORMAT_U8N: value = e[0] / 255.0f; break;
            case SCE_GXM_ATTRIBUTE_FORMAT_S8N: value = std::max(int8_t(e[0]) / 127.0f, -1.0f); break;
            case SCE_GXM_ATTRIBUTE_FORMAT_U16N: value = h / 65535.0f; break;
            case SCE_GXM_ATTRIBUTE_FORMAT_S16N: value = std::max(int16_t(h) / 32767.0f, -1.0f); break;
            case SCE_GXM_ATTRIBUTE_FORMAT_F16: {
                // IEEE half to float (no Wasm half type here).
                const uint32_t sign = uint32_t(h & 0x8000) << 16, exponent = (h >> 10) & 31, mantissa = h & 1023;
                uint32_t bits;
                if (exponent == 31) bits = sign | 0x7f800000 | (mantissa << 13);
                else if (exponent) bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
                else if (mantissa) {
                    uint32_t m = mantissa, shift = 0;
                    while (!(m & 1024)) { m <<= 1; ++shift; }
                    bits = sign | ((113 - shift) << 23) | ((m & 1023) << 13);
                } else bits = sign;
                std::memcpy(&value, &bits, 4);
                break;
            }
            default: __builtin_unreachable();
            }
            std::memcpy(dest, &value, 4);
        }
    }
}

void set_gxm_failure_callback(void (*callback)()) {
    gxm_failure_callback.store(callback, std::memory_order_release);
}
void abort_gxm_waits(EmuEnvState &env) {
    std::vector<ThreadStatePtr> woken;
    {
        const std::lock_guard lock(env.display.mutex);
        env.display.abort.store(true);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        wake_vblank_host_waiters();
#endif
        env.display.fast_vblank_cv.notify_all();
        woken.reserve(env.display.vblank_wait_infos.size());
        for (auto &info : env.display.vblank_wait_infos)
            woken.push_back(std::move(info.target_thread));
        env.display.vblank_wait_infos.clear();
    }
    {
        const std::lock_guard lock(notification_mutex);
        notification_ready.notify_all();
    }
    // wait_vblank takes the thread lock before the display lock.
    for (const auto &target_wait : woken) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        const std::lock_guard<std::mutex> thread_guard(target_wait->mutex);
#endif
        if (target_wait->status == ThreadStatus::wait)
            target_wait->update_status(ThreadStatus::run, ThreadStatus::wait);
    }
    gxm::invalidate_sync_objects(env.gxm);
    env.gxm.display_queue.abort();
}
void wait_gxm_notification(EmuEnvState &env, const volatile uint32_t *value, uint32_t target) {
    std::unique_lock lock(notification_mutex);
    notification_ready.wait(lock, [&] { return env.display.abort.load() || *value == target; });
}
void fail_gxm(EmuEnvState &env) {
    gxm_failed.store(true, std::memory_order_release);
    abort_gxm_waits(env);
    if (const auto callback = gxm_failure_callback.load(std::memory_order_acquire))
        callback();
}
bool CachedTexture::unchanged(const MemState &mem, uint32_t epoch) const {
    return checked_epoch && checked_epoch <= epoch
        && !mem_written_since(mem, source, footprint, checked_epoch)
        && (!palette_size || !mem_written_since(mem, palette, palette_size, checked_epoch));
}
void drain_gxm_scenes(EmuEnvState &env) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    renderer::drain_scene_queue(env);
#endif
}
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
extern "C" EMSCRIPTEN_KEEPALIVE void vita3k_web_gxm_async_fail(uint32_t generation) {
    const std::lock_guard lock(session_mutex);
    if (active_env && generation == active_session_gen.load())
        fail_gxm(*active_env);
}

static void fail_scene_ring(std::unique_lock<std::mutex> lock) {
    const auto generation = active_session_gen.load();
    scene_ring.failed.store(1, std::memory_order_seq_cst);
    scene_ring.producer_waiting.store(0, std::memory_order_seq_cst);
    emscripten_futex_wake(&scene_ring.producer_waiting, 1);
    lock.unlock();
    vita3k_web_gxm_async_fail(generation);
}

SceneBarrier::SceneBarrier() : lock(session_mutex) {
    if (!ring_registered) return;
    generation = active_session_gen.load();
    scene_ring.pending_barriers.fetch_add(1, std::memory_order_seq_cst);
    sequence = scene_ring.head.load(std::memory_order_seq_cst);
}

void SceneBarrier::cancel() {
    if (!generation || generation != active_session_gen.load() || scene_ring.pending_barriers.fetch_sub(1) != 1)
        return;
    // A concurrent drain may have seen the reservation but not yet cleared
    // its wake bit. It will return without looking at head again.
    scene_ring.wakeup_pending.store(0);
    if (scene_ring.head.load() != scene_ring.tail.load() && !try_wake_scene_coordinator())
        fail_scene_ring(std::move(lock));
}

void close_gxm_session() {
    {
        const std::lock_guard lock(session_mutex);
        ring_registered = false;
        ++active_session_gen;
        active_env = nullptr;
    }
    renderer::release_scene_slots();
}

static void collect_scene_timings() {
    timing().queue_wait_us.fetch_add(scene_ring.wait_us.exchange(0), std::memory_order_relaxed);
    timing().submit_us.fetch_add(scene_ring.submit_us.exchange(0), std::memory_order_relaxed);
}
#endif
void gxm_timing_report(std::string &out) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    collect_scene_timings();
#endif
    const auto &t = timing();
    const auto count = [](const Timing::Counter &n) -> unsigned long long { return n.load(std::memory_order_relaxed); };
    if (const auto *counters = geometry_counters()) {
        constexpr const char *names[] = {"direct_vb", "converted_vb", "ib"};
        for (size_t i = 0; i < counters->size(); ++i) {
            const auto &stats = (*counters)[i];
            const auto clean = count(stats.clean), total = count(stats.total);
            append_report(out, "[gxm] clean_geom_ratio %s=%.6f clean=%llu total=%llu\n", names[i],
                total ? double(clean) / total : 0.0, clean, total);
        }
    }
    const auto ms = [&](const Timing::Counter &us) { return count(us) / 1000.0; };
    append_report(out, "[gxm] scene_ms=%.0f (decode_ms=%.0f decodes=%llu hashes=%llu clean=%llu untracked=%llu js_submit_ms=%.0f)"
        " gpu_wait_ms=%.0f surface_syncs=%llu surface_sync_ms=%.0f read_targets=%llu"
        " vb_bytes=%llu converted_vb_bytes=%llu ib_bytes=%llu tex_bytes=%llu uniform_bytes=%llu"
        " msaa_down_passes=%llu transient_depth_passes=%llu persistent_depth_passes=%llu\n",
        ms(t.build_us), ms(t.decode_us), count(t.decodes), count(t.hashes), count(t.clean), count(t.untracked), ms(t.submit_us),
        ms(t.queue_wait_us), count(t.syncs), ms(t.sync_us), count(t.read_targets),
        count(t.vb_bytes), count(t.converted_vb_bytes), count(t.ib_bytes), count(t.tex_bytes), count(t.uniform_bytes),
        count(t.msaa_down_passes), count(t.transient_depth_passes), count(t.persistent_depth_passes));
}
void gxm_survey_report() {
    GXM_GUARD;
    for (const auto &[reason, count] : survey_counts())
        std::printf("[gxm-%s] %8llu %s\n", survey_mode() ? "survey" : "skip",
            static_cast<unsigned long long>(count), reason.c_str());
}
int gxm_initialize(EmuEnvState &env) {
    GXM_GUARD;
    if (env.renderer) return SCE_GXM_ERROR_ALREADY_INITIALIZED;
    geometry_stats = geometry_counters();
    if (geometry_stats)
        for (auto &counter : *geometry_stats) counter.seen.clear();
    if (web_gxm_init(gxm_submission_protocol) != 0) return SCE_GXM_ERROR_DRIVER;
    gxm_failed.store(false, std::memory_order_release);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    struct Registration {
        bool ready = false;
        ~Registration() { if (!ready) close_gxm_session(); }
    } registration;
    const auto generation = ++active_session_gen;
    if (!skip_coordinator_call("gxm-ring")) {
        {
            const std::lock_guard lock(session_mutex);
            active_env = &env;
        }
        if (coordinator_call("gxm-ring", {reinterpret_cast<uintptr_t>(&scene_ring),
                reinterpret_cast<uintptr_t>(scene_descriptors.data()), kRingSlots, generation}) != 0)
            return SCE_GXM_ERROR_DRIVER;
        const std::lock_guard lock(session_mutex);
        ring_registered = true;
    }
#endif
    renderer::reset_gxm_registry();
    if (surface_sync())
        std::puts("[vita3k-web] GXM surface sync: on (rendered targets are read back into guest memory)");
    env.gxm.notification_region = Ptr<uint32_t>(alloc(env.mem, 1024 * 1024, "SceGxmNotificationRegion"));
    if (!env.gxm.notification_region) return SCE_GXM_ERROR_DRIVER;
    memset(env.gxm.notification_region.get(env.mem), 0, 1024 * 1024);
    // Display-queue thread. The desktop backend runs this as a host std::thread
    // that blocks on the queue's condition variables and drives the guest
    // display callback (sceDisplaySetFrameBuf). The browser execution host has
    // no host threads, so the same guest thread is created here (null entry,
    // same priority) and driven cooperatively from
    // sceGxmDisplayQueueAddEntry, its only producer. A dormant thread parks in
    // run_loop without executing the null entry, exactly like desktop.
    const ThreadStatePtr display_queue_thread = env.kernel.create_thread(env.mem, "SceGxmDisplayQueue",
        Ptr<void>(0), SCE_KERNEL_HIGHEST_PRIORITY_USER, SCE_KERNEL_THREAD_CPU_AFFINITY_MASK_DEFAULT,
        SCE_KERNEL_STACK_SIZE_USER_DEFAULT, nullptr);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    std::unique_lock display_guard(env.display.mutex);
#endif
    if (!display_queue_thread || env.display.abort.load() || gxm_failed.load(std::memory_order_acquire)) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        display_guard.unlock();
#endif
        if (display_queue_thread) display_queue_thread->exit_delete(false);
        free(env.mem, env.gxm.notification_region.address());
        env.gxm.notification_region.reset();
        return SCE_GXM_ERROR_DRIVER;
    }
    env.renderer = std::make_unique<WebState>(env);
    env.gxm.display_queue_thread = display_queue_thread->id;
    env.gxm.display_queue.reset();
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    registration.ready = true;
#endif
    std::printf("[vita3k-web] SceGxmDisplayQueue thread=%d callback=%08x dataSize=%u maxPending=%u\n",
        env.gxm.display_queue_thread, env.gxm.params.displayQueueCallback.address(),
        env.gxm.params.displayQueueCallbackDataSize, env.gxm.params.displayQueueMaxPendingCount);
    return 0;
}
int gxm_terminate(EmuEnvState &env) {
    drain_gxm_scenes(env); // before the lock, which the scene thread takes
    GXM_GUARD;
    if (!env.renderer) return SCE_GXM_ERROR_UNINITIALIZED;
    const int result = web_gxm_terminate();
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    if (result == kStaleBarrierResult) return SCE_GXM_ERROR_UNINITIALIZED;
    close_gxm_session();
#endif
    const bool failed = result != 0;
    if (failed)
        fail_gxm(env);
    // The display queue has already stopped, even if its final flush failed.
    if (env.gxm.display_queue_thread) {
        const ThreadStatePtr display_thread = env.kernel.get_thread(env.gxm.display_queue_thread);
        if (display_thread) display_thread->exit_delete(false);
        env.gxm.display_queue_thread = 0;
    }
    gxm::destroy_all_contexts(env, true);
    gxm::destroy_all_render_targets(env, true);
    free(env.mem, env.gxm.notification_region.address());
    env.gxm.notification_region.reset();
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    const std::lock_guard display_guard(env.display.mutex);
#endif
    renderer::reset_gxm_registry();
    env.renderer.reset();
    return failed ? SCE_GXM_ERROR_DRIVER : 0;
}
}

namespace renderer {
SyncWaitResult wishlist(SceGxmSyncObject *sync, uint32_t timestamp, int32_t timeout_micros) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    // Host threads: desktop sync.cpp. subject_done signals under the same lock,
    // so the predicate check and the sleep cannot miss it.
    std::unique_lock<std::mutex> lock(sync->lock);
    const auto shutdown = [&] { return sync->being_deleted || gxm_failed.load(std::memory_order_acquire); };
    const auto ready = [&] { return shutdown() || sync->timestamp_current >= timestamp; };
    if (timeout_micros < 0)
        sync->cond.wait(lock, ready);
    else if (!sync->cond.wait_for(lock, std::chrono::microseconds(timeout_micros), ready))
        return SyncWaitResult::TimedOut;
    return shutdown() ? SyncWaitResult::Shutdown : SyncWaitResult::Ready;
#else
    const double start = emscripten_get_now();
    unsigned spins = 0;
    while (sync->timestamp_current < timestamp) {
        if (sync->being_deleted) return SyncWaitResult::Shutdown;
        if (timeout_micros >= 0 && (emscripten_get_now() - start) * 1000 >= timeout_micros)
            return SyncWaitResult::TimedOut;
        // A wait that never becomes ready would otherwise look like a silent
        // hang (the display-queue drain waits here); report the first waits.
        static unsigned pending_reports = 0;
        if (spins++ == 1 && pending_reports < 8) {
            ++pending_reports;
            std::printf("[gxm-wait] sync current=%u target=%u not ready\n",
                sync->timestamp_current.load(), timestamp);
        }
        emscripten_sleep(1);
    }
    return sync->being_deleted ? SyncWaitResult::Shutdown : SyncWaitResult::Ready;
#endif
}
void subject_done(SceGxmSyncObject *sync, uint32_t timestamp) {
    assert(timestamp <= sync->timestamp_ahead);
    {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        const std::lock_guard<std::mutex> lock(sync->lock);
#endif
        sync->timestamp_current = std::max(sync->timestamp_current.load(), timestamp);
    }
    sync->cond.notify_all();
}
Command *generic_command_allocate() { return new Command{}; }
void generic_command_free(Command *cmd) { delete cmd; }
void reset_command_list(CommandList &list) { list.first = list.last = nullptr; }
void destroy_command_payload(Command &cmd) {
    if (cmd.opcode == CommandOpcode::SetState) {
        CommandHelper h(&cmd);
        if (h.pop<GXMState>() == GXMState::Program)
            h.pop<browser::WebGPUProgramData *>()->release();
    } else if (cmd.opcode == CommandOpcode::SetContext) {
        CommandHelper h(&cmd); h.pop<RenderTarget *>();
        delete h.pop<SceGxmColorSurface *>(); delete h.pop<SceGxmDepthStencilSurface *>();
    } else if (cmd.opcode == CommandOpcode::TransferFill) {
        CommandHelper h(&cmd); h.pop<uint32_t>();
        delete h.pop<const SceGxmTransferImage *>();
    } else if (cmd.opcode == CommandOpcode::TransferCopy) {
        // renderer.cpp transfer_copy: key value, key mask, key mode, images[2].
        CommandHelper h(&cmd); h.pop<uint32_t>(); h.pop<uint32_t>(); h.pop<SceGxmTransferColorKeyMode>();
        delete[] h.pop<const SceGxmTransferImage *>();
    } else if (cmd.opcode == CommandOpcode::TransferDownscale) {
        CommandHelper h(&cmd);
        delete h.pop<const SceGxmTransferImage *>();
        delete h.pop<const SceGxmTransferImage *>();
    } else if (cmd.opcode == CommandOpcode::NewFrame) {
        CommandHelper h(&cmd);
        delete h.pop<DisplayFrameInfo *>();
    }
}
bool create_context(State &s, std::unique_ptr<Context> &ctx) {
    ctx = std::make_unique<WebContext>();
    s.context = ctx.get();
    return true;
}
void destroy_context_during_shutdown(State &s, std::unique_ptr<Context> &ctx) { if (s.context == ctx.get()) s.context = nullptr; ctx.reset(); }
void destroy_context(State &s, std::unique_ptr<Context> &ctx) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    drain_scene_queue(static_cast<WebState &>(s).env); // queued lists still point at this context
#endif
    destroy_context_during_shutdown(s, ctx);
}
bool create_render_target(State &, std::unique_ptr<RenderTarget> &rt, const SceGxmRenderTargetParams *p) {
    if (p->multisampleMode > SCE_GXM_MULTISAMPLE_4X || !p->width || !p->height || p->width > 4096 || p->height > 4096) return false;
    rt = std::make_unique<RenderTarget>(); rt->multisample_mode = p->multisampleMode;
    return true;
}
void destroy_render_target_during_shutdown(State &, std::unique_ptr<RenderTarget> &rt) { rt.reset(); }
void destroy_render_target(State &s, std::unique_ptr<RenderTarget> &rt) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    drain_scene_queue(static_cast<WebState &>(s).env); // queued SetContext commands still point at this target
#endif
    destroy_render_target_during_shutdown(s, rt);
}
// Bounded diagnostic for rejected scenes. Decode the same ABI as the
// production command producers without executing or acknowledging the batch.
static void trace_scene(CommandList &list, MemState &mem) {
    auto dump = [&](const char *name, Ptr<const uint8_t> ptr, size_t size) {
        printf("[gxm-decode] %s address=%08x size=%zu bytes=", name, ptr.address(), size);
        const size_t count = std::min(size, size_t(96));
        if (!ptr || !count || uint64_t(ptr.address()) + size > (uint64_t(1) << 32)
            || !is_valid_addr_range(mem, ptr.address(), uint64_t(ptr.address()) + size)) {
            printf("invalid\n"); return;
        }
        const auto *data = ptr.get(mem);
        for (size_t i = 0; i < count; ++i) printf("%02x", data[i]);
        printf("\n");
    };
    unsigned count = 0;
    for (auto *cmd = list.first; cmd && count++ < 64; cmd = cmd->next) {
        CommandHelper h(cmd);
        switch (cmd->opcode) {
        case CommandOpcode::SetContext: {
            // SetContext is opcode 10; its first payload is a native host
            // RenderTarget* (8 bytes under Memory64), not a 32-bit guest Ptr.
            printf("[gxm-decode] raw opcode=%u first8=", unsigned(cmd->opcode));
            for (unsigned i = 0; i < 8; ++i) printf("%02x", cmd->data[i]);
            const auto *target = h.pop<RenderTarget *>();
            printf(" pointer_bytes=%zu decoded_target=%p\n", sizeof(target), static_cast<const void *>(target));
            const auto *color = h.pop<SceGxmColorSurface *>();
            const auto *depth = h.pop<SceGxmDepthStencilSurface *>();
            if (color) printf("[gxm-decode] surface width=%u height=%u stride=%u address=%08x format=%08x depth=%d\n",
                color->width, color->height, color->strideInPixels, color->data.address(), unsigned(color->colorFormat), depth != nullptr);
            break;
        }
        case CommandOpcode::SetState: {
            const auto kind = h.pop<GXMState>();
            switch (kind) {
            case GXMState::RegionClip: {
                const auto mode = h.pop<SceGxmRegionClipMode>();
                const auto xmin = h.pop<uint32_t>(), xmax = h.pop<uint32_t>();
                const auto ymin = h.pop<uint32_t>(), ymax = h.pop<uint32_t>();
                printf("[gxm-decode] clip mode=%u bounds=%u,%u,%u,%u\n", unsigned(mode), xmin, xmax, ymin, ymax);
                break;
            }
            case GXMState::Viewport: {
                const bool flat = h.pop<bool>();
                printf("[gxm-decode] viewport flat=%d", flat);
                if (!flat) for (int i = 0; i < 6; ++i) printf(" %g", double(h.pop<float>()));
                printf("\n"); break;
            }
            case GXMState::Program: {
                const auto *program = h.pop<browser::WebGPUProgramData *>();
                const bool fragment = h.pop<bool>();
                printf("[gxm-decode] program fragment=%d renderer=%p\n", fragment, static_cast<const void *>(program));
                break;
            }
            case GXMState::UniformBuffer: {
                const auto ptr = h.pop<Ptr<const uint8_t>>();
                const bool vertex = h.pop<bool>();
                const int block = h.pop<int>();
                const auto size = h.pop<uint32_t>();
                printf("[gxm-decode] uniform vertex=%d block=%d\n", vertex, block);
                dump("uniform", ptr, size); break;
            }
            case GXMState::VertexStream: {
                const auto ptr = h.pop<Ptr<const uint8_t>>();
                const auto index = h.pop<size_t>(), size = h.pop<size_t>();
                printf("[gxm-decode] stream index=%zu\n", index);
                dump("vertices", ptr, size); break;
            }
            default: printf("[gxm-decode] state=%u\n", unsigned(kind)); break;
            }
            break;
        }
        case CommandOpcode::Draw: {
            const auto primitive = h.pop<SceGxmPrimitiveType>();
            const auto format = h.pop<SceGxmIndexFormat>();
            const auto ptr = h.pop<Ptr<const uint8_t>>();
            const auto indices = h.pop<uint32_t>(), instances = h.pop<uint32_t>();
            printf("[gxm-decode] draw primitive=%u format=%u count=%u instances=%u\n", unsigned(primitive), unsigned(format), indices, instances);
            dump("indices", ptr, size_t(indices) * (format == SCE_GXM_INDEX_FORMAT_U16 ? 2 : 4));
            break;
        }
        case CommandOpcode::SyncSurfaceData: {
            const auto v = h.pop<SceGxmNotification>(), f = h.pop<SceGxmNotification>();
            printf("[gxm-decode] sync vertex=%08x fragment=%08x\n", v.address.address(), f.address.address());
            break;
        }
        case CommandOpcode::SignalSyncObject:
        case CommandOpcode::WaitSyncObject: {
            const auto sync = h.pop<Ptr<SceGxmSyncObject>>();
            const auto timestamp = h.pop<uint32_t>();
            printf("[gxm-decode] %s sync=%08x timestamp=%u\n",
                cmd->opcode == CommandOpcode::SignalSyncObject ? "signal" : "wait", sync.address(), timestamp);
            break;
        }
        case CommandOpcode::SignalNotification: {
            const auto n = h.pop<SceGxmNotification>();
            printf("[gxm-decode] notification address=%08x value=%u\n", n.address.address(), n.value);
            break;
        }
        case CommandOpcode::NewFrame:
            printf("[gxm-decode] new frame (display-queue entry)\n");
            break;
        default: printf("[gxm-decode] opcode=%u\n", unsigned(cmd->opcode)); break;
        }
    }
}
static void require_guest(MemState &mem, Address address, size_t size) {
    if (!address || !size || uint64_t(address) + size > (uint64_t(1) << 32)
        || !is_valid_addr_range(mem, address, uint64_t(address) + size))
        unsupported("invalid guest draw range");
}

// The producer owns the recording list until submission. Only successfully
// recorded commands take a reference, even if allocation throws.
void set_program(State &state, Context *ctx, Ptr<const void> program, const bool is_fragment) {
    auto &mem = static_cast<WebState &>(state).env.mem;
    browser::WebGPUProgramData *backend;
    bool mask_update = false;
    if (is_fragment) {
        require_guest(mem, program.address(), sizeof(SceGxmFragmentProgram));
        const auto *fp = program.cast<SceGxmFragmentProgram>().get(mem);
        backend = static_cast<browser::WebGPUFragmentProgram &>(*fp->renderer_data).data;
        mask_update = fp->is_maskupdate;
    } else {
        require_guest(mem, program.address(), sizeof(SceGxmVertexProgram));
        const auto *vp = program.cast<SceGxmVertexProgram>().get(mem);
        backend = static_cast<browser::WebGPUVertexProgram &>(*vp->renderer_data).data;
    }
    if (!add_state_set_command(ctx, GXMState::Program, backend, is_fragment, mask_update))
        unsupported("cannot record program binding");
    backend->retain();
}

static void record_geometry(MemState &mem, Geometry kind, Address source, uint32_t size,
    uint32_t uploaded, const browser::WebGPUVertexProgramData::Attribute *attr = nullptr, uint32_t stride = 0);

// --- GXS2 scene stream (browser/web/gxm_scene.js is the only consumer) -------
namespace scene {
constexpr uint32_t kMagic = 0x32535847; // "GXS2"
// RegionOpaque: a Region whose copy reads alpha as 1 (a 1BGR texture over an RGBA8 target).
enum Command : uint32_t { BeginPass = 1, Draw = 2, Texture = 3, EndPass = 4, Region = 6, WriteTexels = 7, RegionOpaque = 8 };
// Dynamic uniform/storage offsets must honour WebGPU's 256-byte minimum.
constexpr size_t kUniformAlign = 256;

struct Writer {
    std::vector<uint32_t> words;
    // Payload bytes. Appends stay inline; growth is the only call, so
    // callers with cleanups do not reach every append through a JS invoke_*
    // wrapper (Emscripten JS exceptions) as they did with vector::resize.
    struct Bytes {
        std::unique_ptr<uint8_t[]> buffer;
        size_t used = 0, capacity = 0;
        uint8_t *data() const { return buffer.get(); }
        size_t size() const { return used; }
        void clear() { used = 0; }
        // Extends to offset + size (zero-filling the alignment gap) and
        // returns the bytes at offset.
        uint8_t *extend(size_t offset, size_t size) {
            if (offset > UINT32_MAX || size > UINT32_MAX - offset || offset < used)
                unsupported("scene payload overflow");
            if (offset + size > capacity)
                grow(offset + size);
            if (offset != used)
                std::memset(buffer.get() + used, 0, offset - used);
            used = offset + size;
            return buffer.get() + offset;
        }
        [[gnu::noinline]] void grow(size_t needed) {
            const size_t grown = std::max(needed, capacity * 2 + 65536);
            auto replacement = std::make_unique<uint8_t[]>(grown);
            if (used)
                std::memcpy(replacement.get(), buffer.get(), used);
            buffer = std::move(replacement);
            capacity = grown;
        }
        uint8_t *reserve(size_t size, size_t alignment, uint32_t &offset) {
            const size_t start = align(used, alignment);
            auto *dest = extend(start, size);
            offset = static_cast<uint32_t>(start);
            return dest;
        }
    } buf_data, tex_data;
    uint64_t serial = 0, pass_serial = 0;
    bool pass_open = false;
    // Open pass: its color address and the index of its snapshot flag word.
    Address pass_address = 0;
    size_t pass_begin_word = 0, pass_snapshot_word = 0;
    std::vector<uint32_t> pass_regions; // region texture ids copied for the open pass
    // Commands that must run before the open pass begins (target region copies).
    void insert_before_pass(std::initializer_list<uint32_t> command) {
        words.insert(words.begin() + pass_begin_word, command);
        for (auto &stream : stream_sites)
            if (stream.site >= pass_begin_word)
                stream.site += static_cast<uint32_t>(command.size());
        pass_begin_word += command.size();
        pass_snapshot_word += command.size();
    }
    uint32_t draws = 0;
    uint32_t pass_first_draw = 0; // `draws` when the open pass began
    // Delay direct copies until submission or a bridge write to guest memory.
    // Rebasing can give overlapping draws different starting addresses.
    struct StreamSite { uint32_t site; Address base; uint32_t size; }; // site: offset word
    std::vector<StreamSite> stream_sites;
    struct Conversion {
        Address source;
        uint32_t stride, format, components, output_format, size;
        auto operator<=>(const Conversion &) const = default;
    };
    std::map<Conversion, uint32_t> conversions;
    uint32_t convert(MemState &mem, const browser::WebGPUVertexProgramData::Attribute &attr,
        Address base, uint32_t stride, uint32_t size) {
        const Conversion key{base + attr.offset, stride, attr.format, attr.components, attr.output_format, size};
        auto it = conversions.lower_bound(key);
        if (it != conversions.end() && it->first == key)
            return it->second;
        uint32_t offset;
        auto *dest = buf_data.reserve(size, 4, offset);
        if (geometry_stats) record_geometry(mem, Geometry::Converted, key.source, size, size, &attr, stride);
        attr.convert(dest, Ptr<const uint8_t>(key.source).get(mem), stride, size);
        conversions.emplace_hint(it, key, offset);
        timing().converted_vb_bytes.fetch_add(size, std::memory_order_relaxed);
        return offset;
    }
    void reset() {
        words.assign(1, kMagic);
        ++serial;
        buf_data.clear();
        tex_data.clear();
        pass_open = false;
        draws = 0;
        stream_sites.clear();
        conversions.clear();
    }
    // Emits the scene-data offset of guest bytes [base, base + size) as a
    // word filled in by copy_streams().
    void stream(Address base, uint32_t size) {
        stream_sites.push_back({static_cast<uint32_t>(words.size()), base, size});
        words.push_back(0);
    }
    void copy_streams(MemState &mem) {
        // A shared copy must leave every WebGPU binding offset word-aligned.
        std::sort(stream_sites.begin(), stream_sites.end(), [](const StreamSite &a, const StreamSite &b) {
            if (a.base % 4 != b.base % 4) return a.base % 4 < b.base % 4;
            return a.base < b.base;
        });
        for (size_t first = 0; first < stream_sites.size();) {
            const Address base = stream_sites[first].base;
            uint64_t end = uint64_t(base) + stream_sites[first].size;
            size_t last = first + 1;
            for (; last < stream_sites.size(); ++last) {
                const auto &next = stream_sites[last];
                if (next.base % 4 != base % 4 || next.base >= end) break;
                end = std::max(end, uint64_t(next.base) + next.size);
            }
            const uint32_t size = end - base;
            if (geometry_stats) record_geometry(mem, Geometry::Direct, base, size, size);
            const uint32_t offset = bytes(Ptr<const uint8_t>(base).get(mem), size, 4);
            timing().vb_bytes.fetch_add(size, std::memory_order_relaxed);
            for (; first < last; ++first) {
                const auto &site = stream_sites[first];
                words[site.site] = offset + (site.base - base);
            }
        }
        stream_sites.clear();
        conversions.clear();
    }
    // Not noexcept: the draw path holds no locals with destructors, so these
    // are direct calls, and noexcept would add a terminate landing pad (an
    // invoke_* wrapper) around their growth calls.
    void word(uint32_t value) { words.push_back(value); }
    void real(float value) { words.push_back(std::bit_cast<uint32_t>(value)); }
    uint32_t bytes(const void *source, size_t size, size_t alignment) {
        uint32_t offset;
        uint8_t *dest = buf_data.reserve(size, alignment, offset);
        if (size)
            std::memcpy(dest, source, size);
        return offset;
    }
};
Writer &writer() {
    static Writer instance;
    return instance;
}
} // namespace scene

// Program ids: one per distinct GXP (renderer_data hash). Translation happens
// on first use; a failed translation disables only draws using that program.
struct ProgramRegistry {
    std::map<Sha256Hash, int> ids;
    uint64_t generation = 1;
    int next_id = 1;
};
ProgramRegistry &programs() {
    static ProgramRegistry registry;
    return registry;
}
template <typename Program>
static int program_id(Program &program) {
    auto &registry = programs();
    if (program.generation == registry.generation && program.gpu_program_id)
        return program.gpu_program_id;
    auto [it, inserted] = registry.ids.try_emplace(program.hash, registry.next_id);
    if (inserted) {
        ++registry.next_id;
        if (web_gxm_register_program(it->second, program.gxp_bytes.data(), program.gxp_bytes.size(), std::is_same_v<Program, browser::WebGPUFragmentProgramData>) != 0)
            it->second = -1;
    }
    program.generation = registry.generation;
    return program.gpu_program_id = it->second;
}

// The layout of a color surface, or false with a reason when the consumer
// cannot address it.
static bool surface_geometry(const SceGxmColorSurface &color, SurfaceGeometry &g, const char *&why) {
    g.width = color.width;
    g.height = color.height;
    g.stride_px = color.strideInPixels;
    g.pixel_bytes = uint32_t(gxm::bits_per_pixel(
        static_cast<SceGxmColorBaseFormat>(color.colorFormat & SCE_GXM_COLOR_BASE_FORMAT_MASK)) / 8);
    switch (color.surfaceType) {
    case SCE_GXM_COLOR_SURFACE_LINEAR: g.layout = Layout::Linear; break;
    case SCE_GXM_COLOR_SURFACE_TILED:
        g.layout = Layout::Tiled;
        if (g.stride_px % 32) { why = "tiled color surface whose stride is not whole tiles"; return false; }
        break;
    case SCE_GXM_COLOR_SURFACE_SWIZZLED:
        g.layout = Layout::Swizzled;
        if (!std::has_single_bit(g.width) || !std::has_single_bit(g.height)) {
            why = "swizzled color surface without power-of-two size";
            return false;
        }
        break;
    default: why = "color surface type"; return false;
    }
    if (!g.pixel_bytes) { why = "color surface format"; return false; }
    return true;
}

// --- Textures -----------------------------------------------------------------
// Render targets the scene stream has rendered, by guest color address. A
// texture whose texels are one's texels samples the GPU target (or a copy of
// the rectangle it covers) instead of memory.
struct RenderedTarget {
    SurfaceGeometry geometry;
    SceGxmColorBaseFormat format = SCE_GXM_COLOR_BASE_FORMAT_U8U8U8U8;
    // Guest writes from this write epoch on are not the GPU's: rendering
    // starts it, and the bridge's own writes of target texels (surface sync,
    // transfers) move it past themselves.
    uint32_t rendered_epoch = 0;
    // Pass order: of two targets over the same memory, the later rendered.
    uint64_t render_order = 0;
};
std::unordered_map<Address, RenderedTarget> &rendered_targets() {
    static std::unordered_map<Address, RenderedTarget> targets;
    return targets;
}

static bool all_pages_written(const MemState &mem, Address base, uint64_t size, uint32_t rendered) {
    const uint64_t end = uint64_t(base) + size;
    constexpr uint64_t page = MemState::guest_page_size;
    for (uint64_t start = base; start < end;) {
        const auto stop = std::min(end, (start / page + 1) * page);
        if (!mem_written_since(mem, Address(start), stop - start, rendered))
            return false;
        start = stop;
    }
    return true;
}

using browser::CachedTexture;
struct TextureCache {
    std::unordered_map<uint64_t, CachedTexture> entries;
    uint32_t next_id = 1;
    uint64_t check_serial = 1;
    uint32_t epoch = 0; // write epoch of the submission being built
};
TextureCache &texture_cache() {
    static TextureCache cache;
    return cache;
}
[[gnu::noinline]] static void record_geometry(MemState &mem, Geometry kind, Address source, uint32_t size,
    uint32_t uploaded, const browser::WebGPUVertexProgramData::Attribute *attr, uint32_t stride) {
    if (attr) {
        const auto count = uploaded / (attr->components * 4);
        size = (count - 1) * stride + attr->components * gxm::attribute_format_size(static_cast<SceGxmAttributeFormat>(attr->format));
    }
    auto &stats = (*geometry_stats)[size_t(kind)];
    stats.total.fetch_add(uploaded, std::memory_order_relaxed);
    if (!size) return; // Gathered vertices have no contiguous source span.
    auto &previous = stats.seen[(uint64_t(source) << 32) | size];
    const auto epoch = texture_cache().epoch;
    if (previous && previous < epoch && !mem_written_since(mem, source, size, previous))
        stats.clean.fetch_add(uploaded, std::memory_order_relaxed);
    previous = epoch;
}

static void reset_gxm_registry() {
    ++programs().generation;
    programs().ids.clear();
    rendered_targets().clear();
    texture_cache().entries.clear();
}

// After the bridge itself wrote guest memory: later writes get a new epoch,
// which rendered targets and texture checks compare against.
static uint32_t advance_write_epoch(MemState &mem) {
    ++texture_cache().check_serial;
    return texture_cache().epoch = mem_next_write_epoch(mem);
}

// Output channel sources: 0..3 = decoded component, 4 = zero, 5 = one.
using ChannelMap = std::array<uint8_t, 4>;
constexpr uint8_t Z = 4, O = 5;
static bool swizzle_map(SceGxmTextureBaseFormat base, uint32_t swizzle, ChannelMap &map) {
    switch (base) {
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8:
    case SCE_GXM_TEXTURE_BASE_FORMAT_S8: {
        static constexpr ChannelMap one[8] = {{0, Z, Z, O}, {0, Z, Z, Z}, {0, O, O, O}, {0, 0, 0, 0},
            {0, 0, 0, Z}, {0, 0, 0, O}, {Z, Z, Z, 0}, {O, O, O, 0}}; // R 000R 111R RRRR 0RRR 1RRR R000 R111
        map = one[(swizzle >> 12) & 7];
        return true;
    }
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8U8:
    case SCE_GXM_TEXTURE_BASE_FORMAT_S8S8: {
        static constexpr ChannelMap two[6] = {{0, 1, Z, O}, {0, 1, Z, Z}, {0, 0, 0, 1}, {1, 1, 1, 0},
            {0, 1, 0, 1}, {1, 0, Z, Z}}; // GR 00GR GRRR RGGG GRGR 00RG
        const uint32_t mode = (swizzle >> 12) & 7;
        if (mode >= 6)
            return false;
        map = two[mode];
        return true;
    }
    case SCE_GXM_TEXTURE_BASE_FORMAT_F32:
    case SCE_GXM_TEXTURE_BASE_FORMAT_F32M:
        // One float component (decoded to float16), swizzled like U8.
        return swizzle_map(SCE_GXM_TEXTURE_BASE_FORMAT_U8, swizzle, map);
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC4:
    case SCE_GXM_TEXTURE_BASE_FORMAT_SBC4:
        // One decompressed component, swizzled like U8.
        return swizzle_map(SCE_GXM_TEXTURE_BASE_FORMAT_U8, swizzle, map);
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC5:
    case SCE_GXM_TEXTURE_BASE_FORMAT_SBC5:
        return swizzle_map(SCE_GXM_TEXTURE_BASE_FORMAT_U8U8, swizzle, map);
    // Formats decoded to four unorm8 components in memory order (palette
    // entries, PVRTC and BC1-3 blocks, U8U3U3U2 expanded) take the
    // four-component orders.
    case SCE_GXM_TEXTURE_BASE_FORMAT_P4:
    case SCE_GXM_TEXTURE_BASE_FORMAT_P8:
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC1:
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC2:
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC3:
    case SCE_GXM_TEXTURE_BASE_FORMAT_PVRT2BPP:
    case SCE_GXM_TEXTURE_BASE_FORMAT_PVRT4BPP:
    case SCE_GXM_TEXTURE_BASE_FORMAT_PVRTII2BPP:
    case SCE_GXM_TEXTURE_BASE_FORMAT_PVRTII4BPP:
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8U3U3U2:
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8:
    case SCE_GXM_TEXTURE_BASE_FORMAT_U4U4U4U4:
    case SCE_GXM_TEXTURE_BASE_FORMAT_U1U5U5U5: {
        // Components are decoded in memory order R(low) G B A(high).
        static constexpr ChannelMap four[8] = {{0, 1, 2, 3}, {2, 1, 0, 3}, {3, 2, 1, 0}, {1, 2, 3, 0},
            {0, 1, 2, O}, {2, 1, 0, O}, {3, 2, 1, O}, {1, 2, 3, O}}; // ABGR ARGB RGBA BGRA 1BGR 1RGB RGB1 BGR1
        map = four[(swizzle >> 12) & 7];
        return true;
    }
    // Three components in memory order R(low) G B; desktop uploads U8U8U8 as
    // GL_RGB8 under the same BGR/RGB swizzles (gl/texture_formats.cpp).
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8:
    case SCE_GXM_TEXTURE_BASE_FORMAT_S8S8S8:
    case SCE_GXM_TEXTURE_BASE_FORMAT_U5U6U5: {
        static constexpr ChannelMap three[2] = {{0, 1, 2, O}, {2, 1, 0, O}}; // BGR RGB
        const uint32_t mode = (swizzle >> 12) & 7;
        if (mode >= 2)
            return false;
        map = three[mode];
        return true;
    }
    default:
        return false;
    }
}
// Decodes one texel of an uncompressed base format into 4 unorm8 components.
static void decode_texel(SceGxmTextureBaseFormat base, const uint8_t *src, uint8_t out[4]) {
    switch (base) {
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8: out[0] = src[0]; break;
    case SCE_GXM_TEXTURE_BASE_FORMAT_S8: out[0] = uint8_t(int8_t(src[0]) + 128); break;
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8U8: out[0] = src[0]; out[1] = src[1]; break;
    case SCE_GXM_TEXTURE_BASE_FORMAT_S8S8: out[0] = uint8_t(int8_t(src[0]) + 128); out[1] = uint8_t(int8_t(src[1]) + 128); break;
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8: std::memcpy(out, src, 4); break;
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8: std::memcpy(out, src, 3); break;
    case SCE_GXM_TEXTURE_BASE_FORMAT_S8S8S8:
        for (int i = 0; i < 3; ++i) out[i] = uint8_t(int8_t(src[i]) + 128);
        break;
    case SCE_GXM_TEXTURE_BASE_FORMAT_U4U4U4U4: {
        const uint16_t v = uint16_t(src[0] | (src[1] << 8));
        for (int i = 0; i < 4; ++i) out[i] = uint8_t(((v >> (4 * i)) & 15) * 17);
        break;
    }
    case SCE_GXM_TEXTURE_BASE_FORMAT_U1U5U5U5: {
        const uint16_t v = uint16_t(src[0] | (src[1] << 8));
        for (int i = 0; i < 3; ++i) out[i] = uint8_t((((v >> (5 * i)) & 31) * 255 + 15) / 31);
        out[3] = (v >> 15) ? 255 : 0;
        break;
    }
    case SCE_GXM_TEXTURE_BASE_FORMAT_U5U6U5: {
        const uint16_t v = uint16_t(src[0] | (src[1] << 8));
        out[0] = uint8_t(((v & 31) * 255 + 15) / 31);
        out[1] = uint8_t((((v >> 5) & 63) * 255 + 31) / 63);
        out[2] = uint8_t((((v >> 11) & 31) * 255 + 15) / 31);
        break;
    }
    default: break;
    }
}

// Block decompression without renderer::texture::decompress_compressed_texture
// and resolve_z_order_compressed_texture: their unknown-format log builds a
// std::string, and once Binaryen inlines them into the command loop that call
// goes through an exception wrapper (hot_path_invokes.mjs). The callers only
// pass BCn or PVRT formats.
static uint8_t bc_format_id(SceGxmTextureBaseFormat base) {
    switch (base) {
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC1: return 1;
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC2: return 2;
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC3: return 3;
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC4: return 4;
    case SCE_GXM_TEXTURE_BASE_FORMAT_SBC4: return 5;
    case SCE_GXM_TEXTURE_BASE_FORMAT_UBC5: return 6;
    case SCE_GXM_TEXTURE_BASE_FORMAT_SBC5: return 7;
    default: return 0;
    }
}
static void decompress_blocks(SceGxmTextureBaseFormat base, uint8_t *dest, const uint8_t *src, uint32_t width, uint32_t height) {
    if (const uint8_t id = bc_format_id(base)) {
        renderer::texture::decompress_bc_image(width, height, src, reinterpret_cast<uint32_t *>(dest), id);
        return;
    }
    const bool two_bpp = base == SCE_GXM_TEXTURE_BASE_FORMAT_PVRT2BPP || base == SCE_GXM_TEXTURE_BASE_FORMAT_PVRTII2BPP;
    const bool pvrtii = base == SCE_GXM_TEXTURE_BASE_FORMAT_PVRTII2BPP || base == SCE_GXM_TEXTURE_BASE_FORMAT_PVRTII4BPP;
    pvr::PVRTDecompressPVRTC(src, two_bpp, width, height, pvrtii, dest);
}

// RGBA8 mip chain of a 2D texture, laid out like renderer/src/texture/cache.cpp
// upload_texture (levels, alignment and swizzle/tiled order), or false with a
// reason when the layout/format is not supported yet.
struct DecodedTexture {
    Address source = 0;     // guest bytes the chain is decoded from
    uint32_t footprint = 0;
    uint32_t width = 0, height = 0, levels = 0;
    bool half_float = false; // levels hold RGBA float16 (F32, F32M), not RGBA unorm8
    std::array<std::pair<uint32_t, uint32_t>, 13> level_bytes; // offset, size in the scene data (4096 = 13 levels)
};
// IEEE half from float: rounds to nearest, flushes values too small for a
// normal half to 0 and clamps large ones to the largest finite half.
static uint16_t float_to_half(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint16_t sign = uint16_t((bits >> 16) & 0x8000);
    const int32_t exponent = int32_t((bits >> 23) & 0xff) - 127 + 15;
    if (((bits >> 23) & 0xff) == 0xff)
        return uint16_t(sign | 0x7c00 | ((bits & 0x7fffff) ? 0x200 : 0)); // inf, NaN
    if (exponent <= 0)
        return sign;
    if (exponent >= 31)
        return uint16_t(sign | 0x7bff);
    const uint32_t mantissa = bits & 0x7fffff;
    uint32_t half = (uint32_t(exponent) << 10) | (mantissa >> 13);
    if ((mantissa & 0x1fff) > 0x1000 || ((mantissa & 0x1fff) == 0x1000 && (half & 1)))
        ++half; // may carry into the exponent, which is still correct
    return uint16_t(sign | std::min<uint32_t>(half, 0x7bff));
}
// `known_hash`: source hash of the copy the GPU already has; when the guest
// bytes still hash to it, nothing is decoded and `decoded.levels` stays 0.
// Video frames (libscemp4/avplayer): two-plane (Y, interleaved UV) or
// three-plane (Y, U, V) 4:2:0, laid out as renderer/src/texture/yuv.cpp reads
// them (chroma after a layout-sized luma plane, rows of the texture stride)
// and converted like its swscale context: BT.601, limited range. Desktop maps
// the YVU and CSC1 swizzles to the same conversion.
static bool decode_yuv420(MemState &mem, const SceGxmTexture &t, scene::Writer &out, DecodedTexture &decoded,
    uint64_t known_hash, uint64_t &source_hash, const char *&why) {
    const auto type = t.texture_type();
    const bool three_planes = gxm::get_base_format(gxm::get_format(t)) == SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P3;
    const uint32_t width = gxm::get_width(t), height = gxm::get_height(t);
    if (type != SCE_GXM_TEXTURE_LINEAR && type != SCE_GXM_TEXTURE_LINEAR_STRIDED) {
        why = "YUV texture outside a linear layout";
        return false;
    }
    if (!width || !height || width > 4096 || height > 4096) {
        why = "texture dimensions";
        return false;
    }
    uint32_t layout_width = width, layout_height = height;
    if (!(t.mip_count == 0xF && type == SCE_GXM_TEXTURE_LINEAR)) {
        layout_width = std::bit_ceil(width);
        layout_height = std::bit_ceil(height);
    }
    const uint32_t stride = type == SCE_GXM_TEXTURE_LINEAR_STRIDED ? gxm::get_stride_in_bytes(t) : align(width, 8);
    const uint64_t luma = uint64_t(layout_width) * layout_height;
    const uint64_t footprint = std::max(luma + luma / 2, uint64_t(stride) * height + luma / 2);
    const Address address = t.data_addr << 2;
    if (!address || footprint > (64u << 20) || !is_valid_addr_range(mem, address, uint64_t(address) + footprint)) {
        why = "texture memory range";
        return false;
    }
    const uint8_t *source = Ptr<const uint8_t>(address).get(mem);
    decoded.source = address;
    decoded.footprint = static_cast<uint32_t>(footprint);
    source_hash = XXH3_64bits(source, footprint);
    if (known_hash && source_hash == known_hash)
        return true;
    decoded.width = width;
    decoded.height = height;
    decoded.levels = 1;
    const uint8_t *u_plane = source + luma, *v_plane = source + luma + luma / 4;
    uint32_t offset = 0;
    uint8_t *dest = out.tex_data.reserve(size_t(width) * height * 4, 4, offset);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t *row = source + size_t(y) * stride;
        for (uint32_t x = 0; x < width; ++x) {
            int u, v;
            if (three_planes) {
                const size_t chroma = size_t(y / 2) * (stride / 2) + x / 2;
                u = u_plane[chroma];
                v = v_plane[chroma];
            } else {
                const size_t chroma = size_t(y / 2) * stride + (x & ~1u);
                u = u_plane[chroma];
                v = u_plane[chroma + 1];
            }
            const int c = 298 * (int(row[x]) - 16), d = u - 128, e = v - 128;
            uint8_t *texel = dest + (size_t(y) * width + x) * 4;
            texel[0] = uint8_t(std::clamp((c + 409 * e + 128) >> 8, 0, 255));
            texel[1] = uint8_t(std::clamp((c - 100 * d - 208 * e + 128) >> 8, 0, 255));
            texel[2] = uint8_t(std::clamp((c + 516 * d + 128) >> 8, 0, 255));
            texel[3] = 255;
        }
    }
    decoded.level_bytes[0] = {offset, width * height * 4};
    return true;
}
static bool decode_texture(MemState &mem, const SceGxmTexture &t, scene::Writer &out, DecodedTexture &decoded,
    const CachedTexture &entry, uint64_t &source_hash, const char *&why) {
    const auto type = t.texture_type();
    const auto format = gxm::get_format(t);
    const auto base = gxm::get_base_format(format);
    if (base == SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P2 || base == SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P3)
        return decode_yuv420(mem, t, out, decoded, entry.hash, source_hash, why);
    ChannelMap map;
    if (!swizzle_map(base, format & SCE_GXM_TEXTURE_SWIZZLE_MASK, map)) {
        static std::map<uint32_t, std::string> reasons;
        auto &reason = reasons[uint32_t(format)];
        if (reason.empty())
            reason = fmt::format("texture base format/swizzle {:#010x}", uint32_t(format));
        why = reason.c_str();
        return false;
    }
    if (type == SCE_GXM_TEXTURE_CUBE || type == SCE_GXM_TEXTURE_CUBE_ARBITRARY) {
        why = "cube texture";
        return false;
    }
    const bool swizzled = type == SCE_GXM_TEXTURE_SWIZZLED || type == SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY;
    const bool paletted = entry.palette_size != 0;
    const bool pvrt = gxm::is_pvrt_format(base), bcn = gxm::is_bcn_format(base);
    const uint32_t width = gxm::get_width(t), height = gxm::get_height(t);
    const uint32_t bpp = gxm::bits_per_pixel(base);
    if (!width || !height || width > 4096 || height > 4096 || !bpp) {
        why = "texture dimensions";
        return false;
    }
    if (pvrt && !swizzled) {
        why = "linear PVRT texture";
        return false;
    }
    const uint32_t max_levels = std::bit_width(std::min(width, height));
    const uint32_t levels = std::min<uint32_t>(std::max<uint32_t>(t.true_mip_count(), 1), max_levels);
    uint32_t layout_width = width, layout_height = height;
    if (!(t.mip_count == 0xF && type == SCE_GXM_TEXTURE_LINEAR)) {
        layout_width = std::bit_ceil(width);
        layout_height = std::bit_ceil(height);
    }
    // renderer/src/texture/cache.cpp upload_texture: rows and strides align
    // to the compression block, and further for linear and tiled layouts;
    // a level's source size counts whole blocks.
    const auto [block_width, block_height] = gxm::get_block_size(base);
    const uint32_t block_bytes = block_width * block_height * bpp / 8;
    const uint32_t block_shift = std::bit_width(block_width * block_height) - 1;
    uint32_t align_width = block_width, align_height = block_height;
    if (type == SCE_GXM_TEXTURE_LINEAR)
        align_width = std::max(align_width, 8u);
    else if (type == SCE_GXM_TEXTURE_TILED)
        align_width = align_height = std::max(align_width, 32u);
    const auto level_shape = [&](uint32_t w, uint32_t h, uint32_t &stride, uint32_t &rows) {
        stride = w, rows = h;
        if (type == SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY) { stride = std::bit_ceil(w); rows = std::bit_ceil(h); }
        if (type == SCE_GXM_TEXTURE_LINEAR_STRIDED) {
            stride = gxm::get_stride_in_bytes(t) * 8 / bpp;
        }
        stride = align(stride, align_width);
        rows = align(rows, align_height);
    };
    const auto level_size = [&](uint32_t lw, uint32_t lh) {
        return uint64_t((uint64_t(align(lw, align_width)) * align(lh, align_height)) >> block_shift) * block_bytes;
    };
    // Source footprint of the whole chain (hashing and bounds).
    uint64_t footprint = 0;
    {
        uint32_t lw = layout_width, lh = layout_height, w = width, h = height;
        for (uint32_t level = 0; level < levels; ++level) {
            uint32_t stride, rows;
            level_shape(w, h, stride, rows);
            const uint64_t level_end = footprint + uint64_t(stride) * rows * bpp / 8;
            footprint = std::max(level_end, footprint + level_size(lw, lh));
            lw = std::max(lw / 2, 1u); lh = std::max(lh / 2, 1u); w = std::max(w / 2, 1u); h = std::max(h / 2, 1u);
        }
    }
    const Address address = t.data_addr << 2;
    if (!address || footprint > (64u << 20) || !is_valid_addr_range(mem, address, uint64_t(address) + footprint)) {
        why = "texture memory range";
        return false;
    }
    if (paletted && (!entry.palette
            || !is_valid_addr_range(mem, entry.palette, uint64_t(entry.palette) + entry.palette_size))) {
        why = "texture palette range";
        return false;
    }
    const uint8_t *source = Ptr<const uint8_t>(address).get(mem);
    decoded.source = address;
    decoded.footprint = static_cast<uint32_t>(footprint);
    source_hash = XXH3_64bits(source, footprint);
    // A palette edit changes the texels without touching the indices.
    if (paletted)
        source_hash ^= XXH3_64bits(Ptr<const uint8_t>(entry.palette).get(mem), entry.palette_size) * 0x9E3779B97F4A7C15ull;
    if (entry.hash && source_hash == entry.hash)
        return true;
    decoded.width = width;
    decoded.height = height;
    decoded.levels = levels;
    // Kept across calls: the draw path holds no locals with destructors (skip_draw).
    static std::vector<uint8_t> linear, expanded;
    uint64_t level_source = 0;
    uint32_t lw = layout_width, lh = layout_height, w = width, h = height;
    for (uint32_t level = 0; level < levels; ++level) {
        uint32_t stride, rows;
        level_shape(w, h, stride, rows);
        const uint8_t *pixels = source + level_source;
        // Bytes per texel of `pixels` once expanded; 0 = decode_texel(base).
        uint32_t texel_bytes = 0;
        uint32_t texel_bpp = bpp;
        if (paletted) {
            // P4 expands two texels per byte: an odd stride writes one past the row.
            expanded.resize((size_t(stride) * rows + 1) * 4);
            const auto *palette = Ptr<const uint32_t>(entry.palette).get(mem);
            if (base == SCE_GXM_TEXTURE_BASE_FORMAT_P8)
                renderer::texture::palette_texture_to_rgba_8(reinterpret_cast<uint32_t *>(expanded.data()), pixels, stride, rows, palette);
            else
                renderer::texture::palette_texture_to_rgba_4(reinterpret_cast<uint32_t *>(expanded.data()), pixels, stride, rows, palette);
            pixels = expanded.data();
            texel_bytes = 4, texel_bpp = 32;
        } else if (base == SCE_GXM_TEXTURE_BASE_FORMAT_U8U3U3U2) {
            expanded.resize(size_t(stride) * rows * 4);
            renderer::texture::convert_U8U3U3U2_to_U8U8U8U8(expanded.data(), pixels, stride, rows);
            pixels = expanded.data();
            texel_bytes = 4, texel_bpp = 32;
        } else if (pvrt) {
            // Decompression also unswizzles.
            expanded.resize(size_t(stride) * rows * 4);
            decompress_blocks(base, expanded.data(), pixels, stride, rows);
            pixels = expanded.data();
            texel_bytes = 4;
        }
        if (!pvrt && (swizzled || type == SCE_GXM_TEXTURE_TILED)) {
            linear.resize(size_t(stride) * rows * texel_bpp / 8);
            if (swizzled && bcn)
                renderer::texture::resolve_z_order_compressed_image(stride, rows, pixels, linear.data(),
                    gxm::get_block_size(base).first * gxm::get_block_size(base).second * bpp / 8);
            else if (swizzled)
                renderer::texture::swizzled_texture_to_linear_texture(linear.data(), pixels, uint16_t(stride), uint16_t(rows), uint8_t(texel_bpp));
            else
                renderer::texture::tiled_texture_to_linear_texture(linear.data(), pixels, uint16_t(stride), uint16_t(rows), uint8_t(texel_bpp));
            pixels = linear.data();
        }
        if (bcn) {
            texel_bytes = gxm::get_num_components(base);
            expanded.resize(size_t(stride) * rows * 4);
            decompress_blocks(base, expanded.data(), pixels, stride, rows);
            pixels = expanded.data();
        }
        const uint32_t bytes_per_pixel = texel_bytes ? texel_bytes : bpp / 8;
        uint32_t offset = 0;
        if (base == SCE_GXM_TEXTURE_BASE_FORMAT_F32 || base == SCE_GXM_TEXTURE_BASE_FORMAT_F32M) {
            // Float texels as RGBA float16 (WebGPU filters rgba16float; F32 is
            // not filterable without an optional feature). F32M is a float with
            // the sign bit ignored (renderer/src/texture/format.cpp).
            const uint32_t sign_mask = base == SCE_GXM_TEXTURE_BASE_FORMAT_F32M ? 0x7fffffffu : 0xffffffffu;
            uint8_t *dest = out.tex_data.reserve(size_t(w) * h * 8, 4, offset);
            for (uint32_t y = 0; y < h; ++y) {
                const uint8_t *row = pixels + size_t(y) * stride * 4;
                for (uint32_t x = 0; x < w; ++x) {
                    uint32_t bits;
                    std::memcpy(&bits, row + size_t(x) * 4, 4);
                    const uint16_t value = float_to_half(std::bit_cast<float>(bits & sign_mask));
                    uint16_t texel[4];
                    for (int i = 0; i < 4; ++i)
                        texel[i] = map[i] == Z ? 0 : map[i] == O ? 0x3c00 : value;
                    std::memcpy(dest + (size_t(y) * w + x) * 8, texel, 8);
                }
            }
            decoded.half_float = true;
            decoded.level_bytes[level] = {offset, w * h * 8};
            level_source += level_size(lw, lh);
            lw = std::max(lw / 2, 1u); lh = std::max(lh / 2, 1u); w = std::max(w / 2, 1u); h = std::max(h / 2, 1u);
            continue;
        }
        uint8_t *dest = out.tex_data.reserve(size_t(w) * h * 4, 4, offset);
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t *row = pixels + size_t(y) * stride * bytes_per_pixel;
            for (uint32_t x = 0; x < w; ++x) {
                uint8_t c[4] = {0, 0, 0, 255};
                const uint8_t *src = row + size_t(x) * bytes_per_pixel;
                if (texel_bytes)
                    std::memcpy(c, src, texel_bytes);
                else
                    decode_texel(base, src, c);
                uint8_t *texel = dest + (size_t(y) * w + x) * 4;
                for (int i = 0; i < 4; ++i)
                    texel[i] = map[i] == Z ? 0 : map[i] == O ? 255 : c[map[i]];
            }
        }
        decoded.level_bytes[level] = {offset, w * h * 4};
        level_source += level_size(lw, lh);
        lw = std::max(lw / 2, 1u); lh = std::max(lh / 2, 1u); w = std::max(w / 2, 1u); h = std::max(h / 2, 1u);
    }
    return true;
}

// The texels of a texture that lie in a rendered target, when they are the
// target's texels: same memory layout and texel format, a whole rectangle
// inside the surface, and not written by the guest since it was rendered
// (memory reused for other data). `overlaps` reports a texture that starts
// inside a target without matching it: like desktop Vita3K it reads guest
// memory, which holds the rendered texels only with surface sync.
struct TargetTexels {
    Address base = 0;
    uint32_t x = 0, y = 0;
    bool whole = false;
    bool alpha_one = false; // the texture reads the target's alpha as 1
};
enum class TargetMatch { None, Mismatch, Written, Texels };
static TargetMatch match_target(const MemState &mem, const SceGxmTexture &t, Address base, const RenderedTarget &target,
    TargetTexels &at) {
    const Address address = t.data_addr << 2;
    const auto &g = target.geometry;
    if (address < base || address - base >= g.footprint())
        return TargetMatch::None;
    const auto type = t.texture_type();
    const auto format = gxm::get_format(t);
    const uint32_t width = gxm::get_width(t), height = gxm::get_height(t);
    // Texel format: the GPU target holds the surface's components in
    // memory order, which a texture reads unswizzled only in the same
    // base format with the identity (ABGR) component order.
    SceGxmTextureBaseFormat expected;
    switch (target.format) {
    case SCE_GXM_COLOR_BASE_FORMAT_U8U8U8U8: expected = SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8; break;
    case SCE_GXM_COLOR_BASE_FORMAT_U2U10U10U10: expected = SCE_GXM_TEXTURE_BASE_FORMAT_U2U10U10U10; break;
    case SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16: expected = SCE_GXM_TEXTURE_BASE_FORMAT_F16F16F16F16; break;
    default: return TargetMatch::Mismatch;
    }
    // The identity order, or for RGBA8 the same order with alpha read as 1
    // (1BGR: Persona 4 Golden draws the previous final frame under each field
    // scene). The latter always takes an opaque region copy.
    const uint32_t swizzle = format & SCE_GXM_TEXTURE_SWIZZLE_MASK;
    const bool alpha_one = expected == SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8 && swizzle == SCE_GXM_TEXTURE_SWIZZLE4_1BGR;
    if (gxm::get_base_format(format) != expected || (swizzle != 0 && !alpha_one))
        return TargetMatch::Mismatch;
    // Layout: the texture's texel (u, v) must be the surface's texel
    // (x + u, y + v) for every texel.
    const uint64_t offset = address - base;
    uint32_t x = 0, y = 0;
    if (!g.texel_at(offset, x, y))
        return TargetMatch::Mismatch;
    switch (g.layout) {
    case Layout::Linear: {
        const uint32_t stride = type == SCE_GXM_TEXTURE_LINEAR_STRIDED ? gxm::get_stride_in_bytes(t)
            : type == SCE_GXM_TEXTURE_LINEAR ? align(width, 8) * g.pixel_bytes : 0;
        if (stride != g.stride_px * g.pixel_bytes)
            return TargetMatch::Mismatch;
        break;
    }
    case Layout::Tiled:
        // Whole tile rows of the same width, starting at a row of tiles.
        if (type != SCE_GXM_TEXTURE_TILED || align(width, 32) != g.stride_px || x || y % 32)
            return TargetMatch::Mismatch;
        break;
    case Layout::Swizzled:
        // The surface itself, or an aligned square block of its Morton order.
        if (type != SCE_GXM_TEXTURE_SWIZZLED
            || !(width == g.width && height == g.height)
            && !(width == height && width <= std::min(g.width, g.height) && offset % (uint64_t(width) * height * g.pixel_bytes) == 0))
            return TargetMatch::Mismatch;
        break;
    }
    // A linear or tiled texture may extend past the surface on the same
    // pitch (a power-of-two texture over a 960x544 target, Persona 4
    // Golden): its texels inside the surface are the target's, the rest is
    // padding the guest never shows. The region copy clips to the surface.
    if (x >= g.width || y >= g.height
        || (g.layout == Layout::Swizzled && (x + width > g.width || y + height > g.height)))
        return TargetMatch::Mismatch;
    const uint32_t covered_width = std::min(width, g.width - x), covered_height = std::min(height, g.height - y);
    // Bytes the texture covers inside the surface: to its last row, tile row or Morton block.
    const uint64_t span = g.layout == Layout::Linear
        ? (uint64_t(covered_height) - 1) * g.stride_px * g.pixel_bytes + uint64_t(covered_width) * g.pixel_bytes
        : g.layout == Layout::Tiled ? uint64_t((covered_height + 31) / 32) * g.stride_px * 32 * g.pixel_bytes
                                    : uint64_t(width) * height * g.pixel_bytes;
    if (mem_written_since(mem, address, span, target.rendered_epoch))
        return TargetMatch::Written;
    // Alpha-one texels need a copy, so they never bind the target itself.
    at = {base, x, y, !alpha_one && x == 0 && y == 0 && width == g.width && height == g.height, alpha_one};
    return TargetMatch::Texels;
}
// Memory rendered long ago may lie under
// newer ones. A match whose texels were not written since it was rendered
// is newer than any guest write there; the last rendered such match wins.
static bool texels_in_target(const MemState &mem, const SceGxmTexture &t, TargetTexels &at, bool &overlaps) {
    overlaps = false;
    bool found = false, written = false;
    uint64_t newest = 0;
    for (const auto &[base, target] : rendered_targets()) {
        TargetTexels candidate;
        switch (match_target(mem, t, base, target, candidate)) {
        case TargetMatch::None: break;
        case TargetMatch::Mismatch: overlaps = true; break;
        case TargetMatch::Written: written = true; break;
        case TargetMatch::Texels:
            if (!found || target.render_order > newest) {
                at = candidate;
                newest = target.render_order;
                found = true;
            }
            break;
        }
    }
    if (found)
        return true;
    if (written)
        overlaps = false; // the guest's own bytes now
    return false;
}
// Reported once per texture format and layout: sampled from guest memory,
// which does not hold the render target's texels without surface sync.
[[gnu::noinline]] static void note_stale_texture(const SceGxmTexture &t) {
    // Plain arrays: this is inlined into the command loop, which must hold
    // no container whose cleanup would route calls through invoke_* wrappers.
    static std::array<std::array<uint32_t, 4>, 32> noted;
    static size_t count = 0;
    const std::array<uint32_t, 4> key = {uint32_t(gxm::get_format(t)), uint32_t(t.texture_type()), gxm::get_width(t), gxm::get_height(t)};
    if (std::find(noted.begin(), noted.begin() + count, key) != noted.begin() + count || count == noted.size())
        return;
    noted[count++] = key;
    std::printf("[gxm-note] texture over a render target in another layout or texel format reads guest memory "
                "(texture format %#010x type %#010x %ux%u)\n", key[0], key[1], key[2], key[3]);
}
// A texture on a target's texels samples the target itself when it covers
// the whole surface (bit 31; bit 30 selects the pre-pass snapshot of the open
// pass's own target), else a copy of its rectangle taken before the open
// pass: what a tile-based GPU reads from memory during the scene.
// Which texture a draw was skipped for: the reason alone does not say. Out of
// line: the draw path must hold no container (invoke_* wrappers).
[[gnu::noinline]] static void report_skipped_texture(const MemState &mem, const SceGxmTexture &t, const char *why) {
    static std::array<Address, 20> reported{};
    static size_t count = 0;
    const Address address = t.data_addr << 2;
    if (count == reported.size() || std::find(reported.begin(), reported.begin() + count, address) != reported.begin() + count)
        return;
    reported[count++] = address;
    uint32_t mapped = 0; // bytes from the start that are valid guest memory
    while (mapped < (64u << 20) && is_valid_addr(mem, address + mapped))
        mapped += 4096;
    std::printf("[gxm-skip] texture %08x format=%08x type=%08x %ux%u mips=%u mapped=%uKiB: %s\n", address,
        uint32_t(gxm::get_format(t)), uint32_t(t.texture_type()), gxm::get_width(t), gxm::get_height(t),
        uint32_t(t.mip_count), mapped / 1024, why);
}
static void bind_target_texels(const SceGxmTexture &t, const TargetTexels &at, scene::Writer &out, BoundTexture &bound) {
    bound.lod_max = 0;
    if (at.whole) {
        bound.id = 0x80000000u | (at.base >> 2);
        if (out.pass_open && at.base == out.pass_address) {
            out.words[out.pass_snapshot_word] |= 1;
            bound.id |= 0x40000000u;
        }
        return;
    }
    const Address address = t.data_addr << 2;
    const uint32_t width = gxm::get_width(t), height = gxm::get_height(t);
    auto &cache = texture_cache();
    const uint32_t identity[4] = {address, width, height, at.alpha_one ? 0x5247314fu /* opaque region */ : 0x52474e52u /* region */};
    auto &entry = cache.entries[XXH3_64bits(identity, sizeof(identity))];
    if (!entry.id)
        entry.id = cache.next_id++;
    if (std::find(out.pass_regions.begin(), out.pass_regions.end(), entry.id) == out.pass_regions.end()) {
        out.pass_regions.push_back(entry.id);
        out.insert_before_pass({at.alpha_one ? scene::RegionOpaque : scene::Region, entry.id, at.base, at.x, at.y, width, height});
    }
    bound.id = entry.id;
}
static bool upload_texture(MemState &mem, const SceGxmTexture &t, scene::Writer &out, CachedTexture &entry, bool unwritten,
    const char *&why);
static bool bind_texture(MemState &mem, const SceGxmTexture &t, scene::Writer &out, BoundTexture &bound, const char *&why) {
    const Address address = t.data_addr << 2;
    // Linear-strided descriptors keep the pitch where the min/mip filters
    // live: min follows mag and there are no mips (sceGxmTextureGetMinFilter).
    const bool strided = t.texture_type() == SCE_GXM_TEXTURE_LINEAR_STRIDED;
    bound.mag = t.mag_filter == SCE_GXM_TEXTURE_FILTER_LINEAR ? 1 : 0;
    bound.min = strided ? bound.mag : t.min_filter == SCE_GXM_TEXTURE_FILTER_LINEAR ? 1 : 0;
    bound.mip = !strided && t.mip_filter ? 1 : 0;
    bound.u = t.uaddr_mode;
    bound.v = t.vaddr_mode;
    bound.lod_max = std::max<uint32_t>(t.true_mip_count(), 1) - 1;
    TargetTexels at;
    bool overlaps = false;
    const bool in_target = texels_in_target(mem, t, at, overlaps);
    GXM_TRACE("texture %08x format=%08x type=%08x %ux%u target=%s base=%08x at=%u,%u whole=%d\n", address,
        uint32_t(gxm::get_format(t)), uint32_t(t.texture_type()), gxm::get_width(t), gxm::get_height(t),
        in_target ? "texels" : overlaps ? "overlap" : "none", at.base, at.x, at.y, int(at.whole));
    if (in_target) {
        bind_target_texels(t, at, out, bound);
        return true;
    }
    if (overlaps && !surface_sync())
        note_stale_texture(t);
    auto &cache = texture_cache();
    // Two bindings can share the indices but use different palettes.
    const auto format = gxm::get_format(t);
    const auto base = gxm::get_base_format(format);
    const uint32_t palette_size = base == SCE_GXM_TEXTURE_BASE_FORMAT_P4 ? 16 * 4
        : base == SCE_GXM_TEXTURE_BASE_FORMAT_P8 ? 256 * 4 : 0;
    const Address palette = palette_size ? Address(t.palette_addr) << 6 : 0;
    const uint32_t identity[] = {address, uint32_t(format), gxm::get_width(t), gxm::get_height(t),
        uint32_t(t.texture_type()), t.true_mip_count(), strided ? uint32_t(gxm::get_stride_in_bytes(t)) : 0u,
        palette, palette_size};
    const uint64_t key = XXH3_64bits(identity, sizeof(identity));
    auto &entry = cache.entries[key];
    if (!entry.id) {
        entry.id = cache.next_id++;
        entry.palette = palette;
        entry.palette_size = palette_size;
    }
    bound.id = entry.id;
    if (!texture_verify() && entry.verified_serial == cache.check_serial) {
        timing().clean.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    const bool unwritten = entry.unchanged(mem, cache.epoch);
    if (unwritten && !texture_verify()) {
        entry.checked_epoch = cache.epoch;
        entry.verified_serial = cache.check_serial;
        timing().clean.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return upload_texture(mem, t, out, entry, unwritten, why);
}
// Written (or never seen): one hash of its guest bytes, decoded only if changed.
[[gnu::noinline]] static bool upload_texture(MemState &mem, const SceGxmTexture &t, scene::Writer &out, CachedTexture &entry,
    bool unwritten, const char *&why) {
    auto &cache = texture_cache();
    DecodedTexture decoded;
    uint64_t hash = 0;
    const double decode_started = emscripten_get_now();
    const bool decoded_ok = decode_texture(mem, t, out, decoded, entry, hash, why);
    add_elapsed(timing().decode_us, decode_started);
    if (!decoded_ok)
        return false;
    timing().hashes.fetch_add(1, std::memory_order_relaxed);
    entry.checked_epoch = cache.epoch;
    entry.verified_serial = cache.check_serial;
    entry.source = decoded.source;
    entry.footprint = decoded.footprint;
    if (!decoded.levels)
        return true;
    if (unwritten) {
        // VITA3K_TEXTURE_VERIFY: the bytes changed without a tracked write.
        if (timing().untracked.fetch_add(1, std::memory_order_relaxed) < 20)
            std::printf("[gxm-verify] untracked write to texture %08x (+%x bytes)\n", entry.source, entry.footprint);
    }
    timing().decodes.fetch_add(1, std::memory_order_relaxed);
    entry.hash = hash;
    out.word(scene::Texture);
    out.word(entry.id);
    out.word(decoded.width);
    out.word(decoded.height);
    // Bit 16: the levels are RGBA float16 (gxm_scene.js TEXTURE).
    out.word(decoded.levels | (decoded.half_float ? 0x10000u : 0u));
    for (uint32_t level = 0; level < decoded.levels; ++level) {
        const auto [offset, size] = decoded.level_bytes[level];
        out.word(offset);
        timing().tex_bytes.fetch_add(size, std::memory_order_relaxed);
        out.word(size);
    }
    return true;
}

// --- State -----------------------------------------------------------------
static void consume_state(WebContext &ctx, CommandHelper &h, MemState &mem) {
    switch (h.pop<GXMState>()) {
    case GXMState::RegionClip: {
        // Snapped to the tile grid in render pixels at the draw (the scene's
        // sample factor comes with SetContext).
        ctx.record.region_clip_mode = h.pop<SceGxmRegionClipMode>();
        for (auto &bound : ctx.region_clip)
            bound = h.pop<uint32_t>();
        break;
    }
    case GXMState::Viewport:
        ctx.record.viewport_flat = h.pop<bool>();
        ctx.has_viewport = true;
        if (!ctx.record.viewport_flat) {
            for (auto &n : ctx.viewport) n = h.pop<float>();
            const float ymin = ctx.viewport[1] + ctx.viewport[4];
            const float ymax = ctx.viewport[1] - ctx.viewport[4] - 1;
            ctx.record.viewport_flip = { 1.0f, (ymin < ymax) ? -1.0f : 1.0f, 1.0f, 1.0f };
            ctx.record.z_offset = ctx.viewport[2];
            ctx.record.z_scale = ctx.viewport[5];
        } else {
            ctx.record.viewport_flip = { 1.0f, -1.0f, 1.0f, 1.0f };
            ctx.record.z_offset = 0.0f;
            ctx.record.z_scale = 1.0f;
        }
        break;
    case GXMState::Program: {
        auto *program = h.pop<browser::WebGPUProgramData *>();
        const bool fragment = h.pop<bool>();
        program->retain();
        if (fragment) {
            if (ctx.fragment) ctx.fragment->release();
            ctx.fragment = static_cast<browser::WebGPUFragmentProgramData *>(program);
            ctx.record.is_maskupdate = h.pop<bool>();
        } else {
            if (ctx.vertex) ctx.vertex->release();
            ctx.vertex = static_cast<browser::WebGPUVertexProgramData *>(program);
        }
        ctx.uniforms[fragment].clear();
        ctx.uniform_blocks[fragment].dirty = true;
        break;
    }
    case GXMState::UniformBuffer: {
        const auto ptr = h.pop<Ptr<const uint8_t>>();
        const bool vertex = h.pop<bool>();
        const int block = h.pop<int>();
        const auto size = h.pop<uint32_t>();
        const ShaderProgram *program = vertex ? static_cast<ShaderProgram *>(ctx.vertex) : ctx.fragment;
        if (!program || block < 0 || size_t(block) >= program->uniform_buffer_sizes.size())
            break;
        const auto offset = program->uniform_buffer_data_offsets[block];
        if (offset == UINT32_MAX) break;
        const size_t total = program->max_total_uniform_buffer_storage * 4;
        const size_t copied = std::min(size_t(size), size_t(program->uniform_buffer_sizes[block]) * 4);
        if (total > 16 * 1024 * 1024 || uint64_t(offset) * 4 + copied > total)
            unsupported("uniform packing overflow");
        require_guest(mem, ptr.address(), copied);
        auto &bytes = ctx.uniforms[vertex ? 0 : 1];
        bytes.resize(total);
        auto *dest = bytes.data() + size_t(offset) * 4;
        std::memcpy(dest, ptr.get(mem), copied);
        ctx.uniform_blocks[vertex ? 0 : 1].dirty = true;
        break;
    }
    case GXMState::Texture: {
        // renderer::set_texture: fragment units 0..15, vertex units from 16.
        const auto index = h.pop<uint32_t>();
        const auto texture = h.pop<SceGxmTexture>();
        auto &units = index < 16 ? ctx.fragment_textures : ctx.vertex_textures;
        auto &unit = units[index & 15];
        if (!unit.bound || std::memcmp(&unit.texture, &texture, sizeof(texture)))
            unit = { true, texture };
        break;
    }
    case GXMState::VertexStream: {
        const auto ptr = h.pop<Ptr<const uint8_t>>();
        const auto index = h.pop<size_t>(), size = h.pop<size_t>();
        if (index < ctx.record.vertex_streams.size())
            ctx.record.vertex_streams[index] = {ptr, size};
        break;
    }
    case GXMState::CullMode:
        ctx.record.cull_mode = h.pop<SceGxmCullMode>();
        break;
    case GXMState::TwoSided:
        ctx.record.two_sided = h.pop<SceGxmTwoSidedMode>();
        break;
    case GXMState::PolygonMode: {
        const bool front = h.pop<bool>();
        const auto mode = h.pop<SceGxmPolygonMode>();
        (front ? ctx.record.front_polygon_mode : ctx.record.back_polygon_mode) = mode;
        break;
    }
    case GXMState::DepthFunc: {
        const bool front = h.pop<bool>();
        const auto func = h.pop<SceGxmDepthFunc>();
        (front ? ctx.record.front_depth_func : ctx.record.back_depth_func) = func;
        break;
    }
    case GXMState::DepthWriteEnable: {
        const bool front = h.pop<bool>();
        const auto mode = h.pop<SceGxmDepthWriteMode>();
        (front ? ctx.record.front_depth_write_mode : ctx.record.back_depth_write_mode) = mode;
        break;
    }
    case GXMState::DepthBias: {
        h.pop<bool>();
        ctx.record.depth_bias_slope = h.pop<int>();
        ctx.record.depth_bias_unit = h.pop<int>();
        break;
    }
    case GXMState::PointLineWidth: {
        const bool front = h.pop<bool>();
        const auto width = h.pop<uint32_t>();
        if (front) ctx.record.line_width = width;
        break;
    }
    case GXMState::StencilFunc: {
        const bool front = h.pop<bool>();
        auto &op = front ? ctx.record.front_stencil_state_op : ctx.record.back_stencil_state_op;
        auto &values = front ? ctx.record.front_stencil_state_values : ctx.record.back_stencil_state_values;
        op.func = h.pop<SceGxmStencilFunc>();
        op.stencil_fail = h.pop<SceGxmStencilOp>();
        op.depth_fail = h.pop<SceGxmStencilOp>();
        op.depth_pass = h.pop<SceGxmStencilOp>();
        values.compare_mask = h.pop<uint8_t>();
        values.write_mask = h.pop<uint8_t>();
        if (ctx.record.is_maskupdate)
            ctx.record.writing_mask = op.func == SCE_GXM_STENCIL_FUNC_NEVER ? 0.0f : 1.0f;
        break;
    }
    case GXMState::StencilRef: {
        const bool front = h.pop<bool>();
        const uint8_t ref = h.pop<unsigned char>();
        (front ? ctx.record.front_stencil_state_values : ctx.record.back_stencil_state_values).ref = ref;
        break;
    }
    case GXMState::FragmentProgramEnable: {
        const bool front = h.pop<bool>();
        const auto mode = h.pop<SceGxmFragmentProgramMode>();
        (front ? ctx.record.front_side_fragment_program_mode : ctx.record.back_side_fragment_program_mode) = mode;
        break;
    }
    case GXMState::VisibilityBuffer:
        h.pop<Ptr<uint32_t>>(); h.pop<uint32_t>();
        break;
    case GXMState::VisibilityIndex:
        h.pop<uint32_t>(); h.pop<bool>(); h.pop<bool>();
        break;
    default:
        unsupported("render state not implemented");
    }
}

// --- Passes ----------------------------------------------------------------
static uint32_t webgpu_color_format(SceGxmColorFormat format) {
    return static_cast<uint32_t>(format);
}
static void end_pass(scene::Writer &out) {
    if (out.pass_open) {
        out.word(scene::EndPass);
        out.pass_open = false;
    }
}
static void begin_pass(WebContext &ctx, scene::Writer &out) {
    end_pass(out);
    const auto &color = ctx.record.color_surface;
    GXM_TRACE("pass target=%08x format=%08x %ux%u stride=%u type=%d downscale=%d depth=%08x store=%u\n", color.data.address(),
        uint32_t(color.colorFormat), color.width, color.height, color.strideInPixels, int(color.surfaceType), int(color.downscale),
        ctx.has_depth_surface ? ctx.depth.depth_data.address() : 0u, ctx.has_depth_surface ? uint32_t(ctx.depth.force_store) : 0u);
    out.pass_begin_word = out.words.size();
    out.pass_regions.clear();
    out.word(scene::BeginPass);
    out.word(color.data.address());
    out.word(webgpu_color_format(color.colorFormat));
    out.word(color.width);
    out.word(color.height);
    // Only memory-backed depth/stencil surfaces with forced load or store need
    // contents preserved across scenes.
    const auto &depth = ctx.depth;
    const bool depth_backed = depth.depth_data || depth.stencil_data;
    const bool persistent = ctx.has_depth_surface && depth_backed && (depth.force_load || depth.force_store);
    out.word(persistent ? 2 : 1);
    auto &passes_by_depth = persistent ? timing().persistent_depth_passes : timing().transient_depth_passes;
    passes_by_depth.fetch_add(1, std::memory_order_relaxed);
    out.word(ctx.has_depth_surface ? static_cast<uint32_t>(depth.get_format()) : 0);
    out.word(ctx.has_depth_surface && depth.force_load ? 1 : 0);
    out.word(ctx.has_depth_surface && depth.force_store ? 1 : 0);
    out.real(ctx.has_depth_surface ? depth.background_depth : 1.0f);
    out.word(ctx.has_depth_surface ? depth.stencil : 0);
    // A guest depth/stencil surface keeps its GPU copy by its own addresses.
    out.word(ctx.has_depth_surface ? depth.depth_data.address() : 0);
    out.word(ctx.has_depth_surface ? depth.stencil_data.address() : 0);
    // Snapshot flags: bit 0 set by bind_texture when a draw samples this
    // pass's own target (the tile-based GPU reads what memory held before the
    // scene); bit 1 set by a draw whose fragment program reads the current
    // color, which splits the pass, so depth and stencil must be kept.
    out.pass_snapshot_word = out.words.size();
    out.word(0);
    // GPU texels per surface texel, and per render pixel (viewport, scissor).
    out.word(ctx.internal_scale * ctx.downscale);
    out.word(ctx.internal_scale);
    out.pass_address = color.data.address();
    out.pass_first_draw = out.draws;
    out.pass_open = true;
    ++out.pass_serial;
    rendered_targets()[out.pass_address] = { ctx.geometry,
        static_cast<SceGxmColorBaseFormat>(color.colorFormat & SCE_GXM_COLOR_BASE_FORMAT_MASK), texture_cache().epoch, out.pass_serial };
}

// --- Draws -----------------------------------------------------------------
static uint32_t topology_index(SceGxmPrimitiveType primitive) {
    switch (primitive) {
    case SCE_GXM_PRIMITIVE_TRIANGLES: return 0;
    case SCE_GXM_PRIMITIVE_TRIANGLE_STRIP: return 1;
    case SCE_GXM_PRIMITIVE_LINES: return 2;
    case SCE_GXM_PRIMITIVE_POINTS: return 4;
    default: return 0; // fans are expanded to lists by the caller
    }
}

static uint32_t emit_uniform(scene::Writer &out, UniformBlock &block, const void *bytes, size_t size, bool compare) {
    if (block.serial == out.serial && block.size == size
        && ((!compare && !block.dirty) || !size || !std::memcmp(out.buf_data.data() + block.offset, bytes, size))) {
        block.dirty = false;
        return block.offset;
    }
    const auto offset = out.bytes(bytes, size, scene::kUniformAlign);
    // Storage bindings always expose at least a vec4, even for an empty stage.
    if (size < 16)
        out.buf_data.extend(size_t(offset) + 16, 0);
    block = {offset, size, out.serial, false};
    timing().uniform_bytes.fetch_add(size, std::memory_order_relaxed);
    return offset;
}

struct IndexRange {
    uint32_t first = UINT32_MAX, last = 0;
};

template <typename Index>
static Index read_index(const uint8_t *bytes, uint32_t n) {
    Index index;
    std::memcpy(&index, bytes + n * sizeof(Index), sizeof(Index));
    return index;
}

template <typename Index>
static IndexRange index_range(const uint8_t *bytes, uint32_t count) {
    IndexRange range;
    for (uint32_t n = 0; n < count; ++n) {
        const Index index = read_index<Index>(bytes, n);
        range.first = std::min(range.first, uint32_t(index));
        range.last = std::max(range.last, uint32_t(index));
    }
    return range;
}

template <typename Index>
static void emit_indices(uint8_t *dest, const uint8_t *source, uint32_t count, uint32_t first, bool fan, bool gather) {
    const auto emit = [&](uint32_t n) {
        const Index index = gather ? n : read_index<Index>(source, n) - first;
        std::memcpy(dest, &index, sizeof(Index));
        dest += sizeof(Index);
    };
    if (fan) {
        for (uint32_t k = 1; k + 1 < count; ++k) {
            emit(0);
            emit(k);
            emit(k + 1);
        }
    } else {
        for (uint32_t k = 0; k < count; ++k)
            emit(k);
    }
}

static void consume_draw(WebContext &ctx, CommandHelper &h, MemState &mem, scene::Writer &out) {
    const auto primitive = h.pop<SceGxmPrimitiveType>();
    const auto format = h.pop<SceGxmIndexFormat>();
    const auto indices = h.pop<Ptr<const uint8_t>>();
    const auto count = h.pop<uint32_t>(), instances = h.pop<uint32_t>();
    if (!out.pass_open || !ctx.has_surface || !ctx.vertex || !ctx.fragment)
        return skip_draw("draw without surface or programs");
    if (instances != 1)
        return skip_draw("instanced draw");
    if (primitive == SCE_GXM_PRIMITIVE_TRIANGLE_EDGES)
        return skip_draw("triangle-edges primitive");
    if (!count || (format != SCE_GXM_INDEX_FORMAT_U16 && format != SCE_GXM_INDEX_FORMAT_U32))
        return skip_draw("index format");
    auto &vertex = *ctx.vertex;
    auto &fragment = *ctx.fragment;
    if (vertex.slot_count > browser::WebGPUVertexProgramData::max_vertex_buffers)
        return skip_draw("too many WebGPU vertex buffers");
    if (fragment.reads_color)
        out.words[out.pass_snapshot_word] |= 2;
    const int vs = program_id(vertex);
    const int fs = program_id(fragment);
    if (vs < 0 || fs < 0)
        return skip_draw("untranslated program");
    GXM_TRACE("draw prim=%d count=%u vs=%d fs=%d\n", int(primitive), count, vs, fs);
    for (int i = 0; i < 2; ++i) {
        const auto &program = i == 0 ? static_cast<const ShaderProgram &>(vertex) : fragment;
        if (ctx.uniforms[i].size() != program.max_total_uniform_buffer_storage * 4)
            ctx.uniforms[i].resize(program.max_total_uniform_buffer_storage * 4);
    }

    // Textures first: their upload commands precede the draw that samples them.
    // Fixed arrays: the draw path keeps no locals with destructors (see skip_draw).
    struct UnitBinding { uint32_t unit; BoundTexture bound; };
    std::array<UnitBinding, 32> units;
    uint32_t unit_count = 0;
    for (int stage = 0; stage < 2; ++stage) {
        const auto used = stage == 0 ? fragment.textures_used : vertex.textures_used;
        auto &bound_units = stage == 0 ? ctx.fragment_textures : ctx.vertex_textures;
        for (uint32_t unit = 0; unit < 16; ++unit) {
            if (!used[unit])
                continue;
            if (!bound_units[unit].bound)
                return skip_draw("sampled texture unit without a texture");
            auto &binding = bound_units[unit];
            if (binding.pass != out.pass_serial || binding.epoch != texture_cache().epoch || texture_verify()) {
                const char *why = "";
                if (!bind_texture(mem, binding.texture, out, binding.resolved, why)) {
                    report_skipped_texture(mem, binding.texture, why);
                    return skip_draw("texture: ", why);
                }
                binding.pass = out.pass_serial;
                binding.epoch = texture_cache().epoch;
            }
            units[unit_count++] = {unit | (stage == 1 ? 16u : 0u), binding.resolved};
        }
    }

    const size_t index_size = format == SCE_GXM_INDEX_FORMAT_U16 ? 2 : 4;
    if (count > UINT32_MAX / index_size)
        unsupported("index data overflow");
    require_guest(mem, indices.address(), size_t(count) * index_size);
    const uint8_t *index_bytes = indices.get(mem);
    const auto range = index_size == 2 ? index_range<uint16_t>(index_bytes, count)
                                       : index_range<uint32_t>(index_bytes, count);
    // Reindex only when the shader cannot observe the original vertex ID.
    constexpr uint32_t max_span_per_index = 4;
    const bool converts = vertex.slot_count > std::popcount(vertex.direct_streams);
    const uint32_t first = !vertex.uses_vertex_id && converts ? range.first : 0;
    const uint64_t span = uint64_t(range.last) - range.first + 1;
    const bool gather = !vertex.uses_vertex_id && (range.last - first > vertex.max_contiguous_index
        || (vertex.max_contiguous_index != UINT32_MAX && span > uint64_t(count) * max_span_per_index));
    const uint32_t highest = gather ? count - 1 : range.last - first;
    const auto index_at = [&](uint32_t n) {
        return index_size == 2 ? read_index<uint16_t>(index_bytes, n) : read_index<uint32_t>(index_bytes, n);
    };

    struct Binding { uint32_t stride, offset, size; Address guest; };
    std::array<Binding, browser::WebGPUVertexProgramData::max_vertex_buffers> bindings{};
    std::array<Address, SCE_GXM_MAX_VERTEX_STREAMS> stream_base{};
    uint32_t direct_slot = 0;
    for (auto mask = vertex.used_streams; mask; mask &= mask - 1) {
        const auto i = std::countr_zero(mask);
        const auto &stream = ctx.record.vertex_streams[i];
        if (gxm::is_stream_instancing(static_cast<SceGxmIndexSource>(vertex.streams[i].indexSource)))
            return skip_draw("instanced vertex stream");
        const uint32_t stride = vertex.streams[i].stride;
        const uint32_t extent = vertex.vertex_extent[i];
        const Address base = stream.data.address();
        if (!base || uint64_t(base) + uint64_t(range.last) * stride + extent > (uint64_t(1) << 32))
            return skip_draw("vertex stream range");
        stream_base[i] = gather ? base : base + first * stride;
        if (gather && stride) {
            for (uint32_t n = 0; n < count; ++n)
                require_guest(mem, base + index_at(n) * stride, extent);
        } else {
            const uint64_t size = uint64_t(highest) * stride + extent;
            if (size > vertex.stream_limit)
                return skip_draw("vertex stream range");
            require_guest(mem, stream_base[i], size);
        }

        const auto &direct = vertex.direct_ranges[i];
        if (!direct.end) continue;
        auto &binding = bindings[direct_slot++];
        const Address source = stream_base[i] + direct.begin;
        if (!gather || !stride) {
            binding = {stride, 0, highest * stride + direct.width(), source};
            continue;
        }
        binding.stride = align(direct.width(), 4u);
        const uint64_t size = uint64_t(highest) * binding.stride + direct.width();
        if (size > UINT32_MAX) unsupported("gathered vertex data overflow");
        binding.size = size;
        auto *dest = out.buf_data.reserve(binding.size, 4, binding.offset);
        for (uint32_t n = 0; n < count; ++n) {
            const auto *src = Ptr<const uint8_t>(source + index_at(n) * stride).get(mem);
            std::memcpy(dest + n * binding.stride, src, direct.width());
        }
        if (geometry_stats) record_geometry(mem, Geometry::Direct, source, 0, binding.size);
        timing().vb_bytes.fetch_add(size, std::memory_order_relaxed);
    }
    const uint32_t attribute_count = vertex.attribute_count;
    const auto &attributes = vertex.attributes;
    for (uint32_t k = 0; k < attribute_count; ++k) {
        const auto &attr = attributes[k];
        if (!attr.needs_conversion)
            continue;
        const uint64_t size = attr.converted_size(highest);
        if (size > UINT32_MAX)
            unsupported("converted vertex data overflow");
        auto &copy = bindings[attr.slot];
        copy.size = uint32_t(size);
        copy.stride = attr.converted_stride;
        const Address base = stream_base[attr.stream];
        const uint32_t stride = vertex.streams[attr.stream].stride;
        if (gather && stride) {
            auto *dest = out.buf_data.reserve(copy.size, 4, copy.offset);
            for (uint32_t n = 0; n < count; ++n) {
                const auto *src = Ptr<const uint8_t>(base + index_at(n) * stride + attr.offset).get(mem);
                attr.convert(dest + n * copy.stride, src, stride, copy.stride);
            }
            if (geometry_stats) record_geometry(mem, Geometry::Converted, base, 0, copy.size);
            timing().converted_vb_bytes.fetch_add(size, std::memory_order_relaxed);
        } else {
            copy.offset = out.convert(mem, attr, base, stride, copy.size);
        }
    }
    const size_t output_index_size = gather && count > 65536 ? 4 : index_size;
    uint32_t index_offset = 0, index_count = count;
    const bool fan = primitive == SCE_GXM_PRIMITIVE_TRIANGLE_FAN;
    if (fan) {
        if (count < 3)
            return;
        if (count - 2 > UINT32_MAX / 3 / output_index_size)
            unsupported("triangle fan overflow");
        index_count = (count - 2) * 3;
    }
    if (!gather && !first && !fan) {
        index_offset = out.bytes(index_bytes, size_t(count) * index_size, 4);
    } else {
        if (index_count > UINT32_MAX / output_index_size)
            unsupported("index data overflow");
        auto *dest = out.buf_data.reserve(size_t(index_count) * output_index_size, 4, index_offset);
        if (output_index_size == 2)
            emit_indices<uint16_t>(dest, index_bytes, count, first, fan, gather);
        else
            emit_indices<uint32_t>(dest, index_bytes, count, first, fan, gather);
    }
    if (geometry_stats) record_geometry(mem, Geometry::Index, indices.address(), count * index_size, index_count * output_index_size);
    timing().ib_bytes.fetch_add(size_t(index_count) * output_index_size, std::memory_order_relaxed);

    // Render info blocks (see renderer/src/vulkan/scene.cpp). Render pixels:
    // the surface times its downscale; the shaders see guest coordinates,
    // render pixels / samples (screen size, gl_FragCoord / res_multiplier).
    const int32_t render_width = int32_t(ctx.geometry.width * ctx.downscale);
    const int32_t render_height = int32_t(ctx.geometry.height * ctx.downscale);
    const float samples = float(ctx.samples);
    const float vs_info[12] = {ctx.record.viewport_flip[0], ctx.record.viewport_flip[1],
        ctx.record.viewport_flip[2], ctx.record.viewport_flip[3], ctx.record.viewport_flat ? 0.0f : 1.0f,
        render_width / samples, render_height / samples, ctx.record.z_offset, ctx.record.z_scale, 0, 0, 0};
    const float fs_info[8] = {
        ctx.record.back_side_fragment_program_mode == SCE_GXM_FRAGMENT_PROGRAM_DISABLED ? 1.0f : 0.0f,
        ctx.record.front_side_fragment_program_mode == SCE_GXM_FRAGMENT_PROGRAM_DISABLED ? 1.0f : 0.0f,
        ctx.record.writing_mask, 0.0f, float(ctx.internal_scale * ctx.samples), 0, 0, 0}; // [4] res_multiplier
    const uint32_t vs_info_offset = emit_uniform(out, ctx.info_blocks[0], vs_info, sizeof(vs_info), true);
    if (gxm_tracing()) {
        GXM_TRACE("  vs_info flip=%.2f,%.2f flag=%.0f screen=%.0fx%.0f z=%.3f+%.3f uniforms=%zu/%zu\n", vs_info[0], vs_info[1], vs_info[4],
            vs_info[5], vs_info[6], vs_info[7], vs_info[8], ctx.uniforms[0].size(), ctx.uniforms[1].size());
        if (const size_t floats = std::min<size_t>(ctx.uniforms[0].size() / 4, 16)) {
            float u[16] = {};
            std::memcpy(u, ctx.uniforms[0].data(), floats * 4);
            GXM_TRACE("  vs_uniforms %g,%g,%g,%g | %g,%g,%g,%g | %g,%g,%g,%g | %g,%g,%g,%g\n", u[0], u[1], u[2], u[3], u[4], u[5],
                u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
        }
        for (uint32_t k = 0; k < attribute_count; ++k) {
            const auto &attr = attributes[k];
            if (attr.needs_conversion) {
                const auto &copy = bindings[attr.slot];
                float first[3] = {};
                for (uint32_t c = 0; c < std::min(attr.components, 3u); ++c) {
                    uint32_t bits;
                    std::memcpy(&bits, out.buf_data.data() + copy.offset + c * 4, 4);
                    first[c] = attr.output_format == browser::WebGPUVertexProgramData::uint32_format ? float(bits)
                        : attr.output_format == browser::WebGPUVertexProgramData::sint32_format ? float(int32_t(bits))
                        : std::bit_cast<float>(bits);
                }
                GXM_TRACE("  attr loc=%u converted from fmt=%u to fmt=%u x%u stride=%u bytes=%u v0=%g,%g,%g\n",
                    attr.location, attr.format, attr.output_format, attr.components, copy.stride, copy.size, first[0], first[1], first[2]);
                continue;
            }
            const auto &binding = bindings[attr.slot];
            const uint8_t *source = binding.guest ? Ptr<const uint8_t>(binding.guest + attr.offset).get(mem)
                                                 : out.buf_data.data() + binding.offset + attr.offset;
            float v[4] = {};
            if (attr.format == SCE_GXM_ATTRIBUTE_FORMAT_F32)
                std::memcpy(v, source, std::min<uint32_t>(attr.components, 4) * 4);
            GXM_TRACE("  attr loc=%u fmt=%u x%u stride=%u v0=%g,%g,%g,%g\n", attr.location, attr.format, attr.components,
                binding.stride, v[0], v[1], v[2], v[3]);
        }
    }
    const uint32_t fs_info_offset = emit_uniform(out, ctx.info_blocks[1], fs_info, sizeof(fs_info), true);
    const uint32_t vs_uniforms = emit_uniform(out, ctx.uniform_blocks[0], ctx.uniforms[0].data(), ctx.uniforms[0].size(), false);
    const uint32_t fs_uniforms = emit_uniform(out, ctx.uniform_blocks[1], ctx.uniforms[1].data(), ctx.uniforms[1].size(), false);

    // Viewport rect (vulkan sync_viewport_real, positive height) and scissor,
    // in render pixels.
    float vx = 0, vy = 0, vw = float(render_width), vh = float(render_height);
    if (!ctx.record.viewport_flat && ctx.has_viewport) {
        vw = std::abs(2 * ctx.viewport[3]) * samples;
        vh = 2 * ctx.viewport[4] * samples;
        vy = (ctx.viewport[1] - ctx.viewport[4]) * samples;
        vx = (ctx.viewport[0] - std::abs(ctx.viewport[3])) * samples;
        if (vh < 0) { vy += vh; vh = -vh; }
    }
    int32_t sx = 0, sy = 0, sw = render_width, sh = render_height;
    switch (ctx.record.region_clip_mode) {
    case SCE_GXM_REGION_CLIP_ALL: sw = sh = 0; break;
    case SCE_GXM_REGION_CLIP_OUTSIDE: {
        // state_set.cpp region_clip: render-pixel bounds snap to the tile grid.
        const auto &clip = ctx.region_clip;
        sx = int32_t(align_down(clip[0] * ctx.samples, SCE_GXM_TILE_SIZEX));
        sy = int32_t(align_down(clip[2] * ctx.samples, SCE_GXM_TILE_SIZEY));
        sw = std::max(int32_t(align(clip[1] * ctx.samples, SCE_GXM_TILE_SIZEX)) - sx, 0);
        sh = std::max(int32_t(align(clip[3] * ctx.samples, SCE_GXM_TILE_SIZEY)) - sy, 0);
        break;
    }
    default: break; // NONE, and INSIDE (unimplemented upstream as well)
    }
    sx = std::clamp(sx, 0, render_width); sy = std::clamp(sy, 0, render_height);
    sw = std::clamp(sw, 0, render_width - sx); sh = std::clamp(sh, 0, render_height - sy);
    GXM_TRACE("  clip mode=%d raw=%u,%u,%u,%u scissor=%d,%d %dx%d viewport=%.1f,%.1f %.1fx%.1f flat=%d render=%dx%d\n",
        int(ctx.record.region_clip_mode), ctx.region_clip[0], ctx.region_clip[1], ctx.region_clip[2], ctx.region_clip[3],
        sx, sy, sw, sh, vx, vy, vw, vh, int(ctx.record.viewport_flat), render_width, render_height);

    const auto &blend = fragment.blend;
    const bool two_sided = ctx.record.two_sided == SCE_GXM_TWO_SIDED_ENABLED;
    const auto &front_op = ctx.record.front_stencil_state_op;
    const auto &back_op = two_sided ? ctx.record.back_stencil_state_op : front_op;
    const auto &front_values = ctx.record.front_stencil_state_values;
    const bool fragment_disabled = ctx.record.front_side_fragment_program_mode == SCE_GXM_FRAGMENT_PROGRAM_DISABLED
        || fragment.no_effect;

    out.word(scene::Draw);
    out.word(uint32_t(vs));
    out.word(uint32_t(fs));
    out.word(ctx.record.cull_mode == SCE_GXM_CULL_CW ? 1 : ctx.record.cull_mode == SCE_GXM_CULL_CCW ? 2 : 0);
    out.word(topology_index(primitive));
    for (const uint32_t value : {blend.color_mask, blend.color_func, blend.alpha_func, blend.color_src,
             blend.color_dst, blend.alpha_src, blend.alpha_dst})
        out.word(value);
    out.word(fragment_disabled ? 1 : 0);
    out.word(uint32_t(ctx.record.front_depth_func) >> 22);
    out.word(ctx.record.front_depth_write_mode == SCE_GXM_DEPTH_WRITE_ENABLED ? 1 : 0);
    for (const auto *op : {&front_op, &back_op}) {
        out.word(uint32_t(op->func) >> 25);
        out.word(uint32_t(op->stencil_fail));
        out.word(uint32_t(op->depth_fail));
        out.word(uint32_t(op->depth_pass));
    }
    out.word(front_values.compare_mask);
    out.word(front_values.write_mask);
    out.word(front_values.ref);
    out.word(vertex.slot_count);
    for (uint32_t i = 0; i < vertex.slot_count; ++i) {
        const auto &binding = bindings[i];
        out.word(binding.stride);
        if (binding.guest)
            out.stream(binding.guest, binding.size);
        else
            out.word(binding.offset);
        out.word(binding.size);
    }
    out.word(attribute_count);
    for (uint32_t i = 0; i < attribute_count; ++i) {
        const auto &a = attributes[i];
        out.word(a.location);
        out.word(a.slot);
        out.word(a.needs_conversion ? 0 : a.offset);
        out.word(a.output_format);
        out.word(a.components);
    }
    out.word(uint32_t(output_index_size));
    out.word(index_count);
    out.word(index_offset);
    out.real(vx); out.real(vy); out.real(vw); out.real(vh);
    out.word(uint32_t(sx)); out.word(uint32_t(sy)); out.word(uint32_t(sw)); out.word(uint32_t(sh));
    out.word(vs_info_offset);
    out.word(fs_info_offset);
    out.word(vs_uniforms);
    out.word(uint32_t(ctx.uniforms[0].size()));
    out.word(fs_uniforms);
    out.word(uint32_t(ctx.uniforms[1].size()));
    out.word(unit_count);
    for (uint32_t i = 0; i < unit_count; ++i) {
        const auto &[unit, bound] = units[i];
        for (const uint32_t value : {unit, bound.id, bound.min, bound.mag, bound.mip, bound.u, bound.v, bound.lod_max})
            out.word(value);
    }
    ++out.draws;
}

static int wait_for_gpu_capacity() {
    const double started = emscripten_get_now();
    const int result = web_gxm_wait_capacity();
    add_elapsed(timing().queue_wait_us, started);
    return result;
}

#ifdef __EMSCRIPTEN_SHARED_MEMORY__
struct SceneRing {
    struct Slot {
        std::vector<uint32_t> words;
        scene::Writer::Bytes buf, tex;
    };
    std::array<Slot, browser::kRingSlots> slots;
    uint32_t reclaimed_tail = 0;

    // Only the producer reclaims storage on enqueue, completion waits, drain and termination.
    void reclaim_accepted_slots() {
        constexpr size_t kMaxRecycledBytes = 2 << 20;
        const auto tail = browser::scene_ring.tail.load(std::memory_order_acquire);
        while (reclaimed_tail != tail) {
            auto &slot = slots[reclaimed_tail++ & (slots.size() - 1)];
            if (slot.words.capacity() > kMaxRecycledBytes / sizeof(uint32_t))
                std::vector<uint32_t>().swap(slot.words);
            if (slot.buf.capacity > kMaxRecycledBytes) slot.buf = {};
            if (slot.tex.capacity > kMaxRecycledBytes) slot.tex = {};
        }
    }
};
static SceneRing payloads;

void release_scene_slots() {
    payloads.slots = {};
    payloads.reclaimed_tail = browser::scene_ring.tail.load();
}

static bool wait_ring_tail(uint32_t sequence) {
    const bool accepted = browser::wait_for_scene(sequence);
    payloads.reclaim_accepted_slots();
    return accepted;
}

static bool enqueue_scene(scene::Writer &out) {
    using namespace browser;
    static_assert(std::has_single_bit(kRingSlots));
    const auto head = scene_ring.head.load(std::memory_order_relaxed);
    if (!wait_ring_tail(head + 1 - kRingSlots))
        return false;
    const auto index = head & (kRingSlots - 1);
    auto &slot = payloads.slots[index];
    slot.words.swap(out.words);
    std::swap(slot.buf, out.buf_data);
    std::swap(slot.tex, out.tex_data);
    scene_descriptors[index] = {reinterpret_cast<uintptr_t>(slot.words.data()), slot.words.size(),
        reinterpret_cast<uintptr_t>(slot.buf.data()), slot.buf.size(),
        reinterpret_cast<uintptr_t>(slot.tex.data()), slot.tex.size()};
    scene_ring.head.store(head + 1, std::memory_order_seq_cst);
    if (!(head & (kRingSlots - 1)))
        collect_scene_timings();
    if (try_wake_scene_coordinator()) return true;
    fail_scene_ring(std::unique_lock(session_mutex));
    return false;
}
#endif

static bool submit_scene(scene::Writer &out, MemState &mem) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    if (browser::skip_coordinator_call("gxm-submit-v2")) {
        out.reset();
        return true;
    }
    if (browser::scene_ring.failed.load(std::memory_order_acquire)) {
        out.reset();
        return false;
    }
#endif
    end_pass(out);
    out.copy_streams(mem);
    // WebGPU writes whole words (writeBuffer throws otherwise and the scene
    // is lost); the last append, an index list or a stream copy, may end
    // mid-word.
    if (out.buf_data.size() % 4)
        out.buf_data.extend(align(out.buf_data.size(), 4), 0);
    GXM_TRACE("submit draws=%u buffer=%zu vb_bytes=%llu converted_vb_bytes=%llu\n", out.draws, out.buf_data.size(),
        static_cast<unsigned long long>(timing().vb_bytes.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(timing().converted_vb_bytes.load(std::memory_order_relaxed)));
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    const bool accepted = out.words.size() <= 1 || enqueue_scene(out);
    out.reset();
    return accepted;
#else
    int result = 0;
    if (out.words.size() > 1) {
        bool prepared = false;
        for (;;) {
            const double started = emscripten_get_now();
            result = web_gxm_submit_direct(out.words.data(), uint32_t(out.words.size()), out.buf_data.data(), uint32_t(out.buf_data.size()),
                out.tex_data.data(), uint32_t(out.tex_data.size()), prepared);
            prepared = true;
            add_elapsed(timing().submit_us, started);
            if (result != 1) break;
            // Do not reset the writer or publish notifications until the
            // complete stream has been accepted, including capacity retries.
            if (wait_for_gpu_capacity() != 0 || gxm_failed.load(std::memory_order_acquire)) { result = -1; break; }
        }
    }
    out.reset();
    return result == 0;
#endif
}

#ifdef __EMSCRIPTEN_SHARED_MEMORY__
struct StaleSurfaceRead {};
#endif

// Surface sync (VITA3K_SURFACE_SYNC=1) of one color surface a submitted scene
// drew into: its GPU target is copied into the guest texels the surface
// describes, in its layout, and the write is tracked so textures cached from
// those bytes are checked again.
struct SurfaceReadback {
    Address address = 0;
    SurfaceGeometry geometry;
};
// Marked texels of a rendered target, taken from guest memory into its GPU
// copy (WRITE_TEXELS): the rectangle around them in the target's texel
// bytes and, unless every texel in it is marked, a mask. `marks` is one byte
// per surface texel, row by row (unused with `all`).
struct TexelMarks {
    uint32_t x0 = UINT32_MAX, y0 = UINT32_MAX, x1 = 0, y1 = 0, count = 0;
    void add(uint32_t x, uint32_t y) {
        x0 = std::min(x0, x); y0 = std::min(y0, y); x1 = std::max(x1, x); y1 = std::max(y1, y);
        ++count;
    }
};
static void write_texels(MemState &mem, scene::Writer &out, Address base, const SurfaceGeometry &g,
    const TexelMarks &marked, const uint8_t *marks) {
    const uint32_t w = marked.x1 - marked.x0 + 1, h = marked.y1 - marked.y0 + 1;
    uint32_t data_offset = 0, mask_offset = 0xffffffffu;
    const size_t count = size_t(w) * h;
    uint8_t *texels = out.tex_data.reserve(count * g.pixel_bytes, 4, data_offset);
    {
        const std::lock_guard lock(mem.generation_mutex);
        require_guest(mem, base, g.footprint());
        const uint8_t *guest = Ptr<const uint8_t>(base).get(mem);
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x)
                std::memcpy(texels + (size_t(y) * w + x) * g.pixel_bytes, guest + g.byte_offset(marked.x0 + x, marked.y0 + y), g.pixel_bytes);
    }
    const bool masked = marked.count != count;
    if (masked) {
        uint8_t *mask = out.tex_data.reserve(count, 4, mask_offset);
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x)
                mask[size_t(y) * w + x] = marks[size_t(marked.y0 + y) * g.width + marked.x0 + x] ? 0xff : 0;
    }
    timing().tex_bytes.fetch_add(count * (g.pixel_bytes + masked), std::memory_order_relaxed);
    for (const uint32_t value : {uint32_t(scene::WriteTexels), base, marked.x0, marked.y0, w, h, data_offset, mask_offset})
        out.word(value);
}
// The GPU texels of a rendered target, box-filtered to its guest size, as
// tight rows. Its own buffer: the guest thread suspends until the copy
// arrives, and another thread may read a surface meanwhile.
static std::vector<uint8_t> read_target(MemState &mem, const SurfaceReadback &r) {
    const auto &g = r.geometry;
    {
        const std::lock_guard lock(mem.generation_mutex);
        require_guest(mem, r.address, g.footprint());
    }
    std::vector<uint8_t> rows(size_t(g.width) * g.pixel_bytes * g.height);
    GXM_TRACE("read_target %08x\n", r.address);
    timing().read_targets.fetch_add(1, std::memory_order_relaxed);
    const int result = web_gxm_sync_surface(r.address, rows.data(), g.width, g.height, g.pixel_bytes);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    if (result == browser::kStaleBarrierResult) throw StaleSurfaceRead{};
#endif
    if (result != 0)
        unsupported("surface sync failed (see browser log)");
    return rows;
}
static void sync_surface(MemState &mem, const SurfaceReadback &r) {
    const auto &g = r.geometry;
    const double started = emscripten_get_now();
    const auto rows = read_target(mem, r);
    const size_t row = size_t(g.width) * g.pixel_bytes;
    {
        const std::lock_guard mem_guard(mem.generation_mutex);
        require_guest(mem, r.address, g.footprint());
        uint8_t *guest = Ptr<uint8_t>(r.address).get(mem);
        for (uint32_t y = 0; y < g.height; ++y) {
            const uint8_t *source = rows.data() + y * row;
            if (g.layout == Layout::Linear) {
                std::memcpy(guest + g.byte_offset(0, y), source, row);
                continue;
            }
            for (uint32_t x = 0; x < g.width; ++x)
                std::memcpy(guest + g.byte_offset(x, y), source + size_t(x) * g.pixel_bytes, g.pixel_bytes);
        }
        mem_mark_written(mem, r.address, g.footprint());
    }
    // The GPU target and these bytes now agree (texels_in_target).
    rendered_targets()[r.address].rendered_epoch = advance_write_epoch(mem);
    add_elapsed(timing().sync_us, started);
    timing().syncs.fetch_add(1, std::memory_order_relaxed);
}

// --- Transfers ----------------------------------------------------------------
// Transfers run on the CPU over guest memory, as renderer/src/transfer.cpp
// does. A source inside a rendered target is first read back (its GPU texels
// are the truth unless surface sync already keeps memory current), and every
// rendered target whose texels a transfer wrote gets them from memory again,
// in stream order with the scenes around it.
struct TransferImage {
    Address address = 0;
    SurfaceGeometry geometry; // texel addressing of the image
    uint32_t x = 0, y = 0, width = 0, height = 0;
    uint64_t begin = 0, end = 0; // byte range of the rectangle, relative to address
};
// Addressing of a transfer image (transfer.cpp compute_offset: tiled rows of
// stride / 32 tiles, swizzled Morton order over the transfer size), or false
// for an image the guest cannot have meant.
static bool transfer_image(MemState &mem, const SceGxmTransferImage &image, SceGxmTransferType type,
    uint32_t width, uint32_t height, TransferImage &out) {
    const uint32_t bits = gxm::get_bits_per_pixel(image.format);
    if (!bits || bits % 8 || !width || !height || width > 4096 || height > 4096 || image.x > 4096 || image.y > 4096)
        return false;
    auto &g = out.geometry;
    g.pixel_bytes = bits / 8;
    switch (type) {
    case SCE_GXM_TRANSFER_LINEAR: g.layout = Layout::Linear; break;
    case SCE_GXM_TRANSFER_TILED: g.layout = Layout::Tiled; break;
    case SCE_GXM_TRANSFER_SWIZZLED: g.layout = Layout::Swizzled; break;
    default: return false;
    }
    if (g.layout == Layout::Swizzled) {
        if (!std::has_single_bit(width) || !std::has_single_bit(height) || image.x || image.y)
            return false;
        g.width = width;
        g.height = height;
        g.stride_px = width;
    } else {
        if (image.stride <= 0 || image.stride % g.pixel_bytes)
            return false;
        g.stride_px = uint32_t(image.stride) / g.pixel_bytes;
        g.width = image.x + width;
        g.height = image.y + height;
        if (g.width > g.stride_px || (g.layout == Layout::Tiled && g.stride_px % 32))
            return false;
    }
    out.address = image.address.address();
    out.x = image.x;
    out.y = image.y;
    out.width = width;
    out.height = height;
    out.begin = g.byte_offset(image.x, image.y);
    out.end = g.footprint();
    if (!out.address || uint64_t(out.address) + out.end > (uint64_t(1) << 32)
        || !is_valid_addr_range(mem, out.address, uint64_t(out.address) + out.end))
        return false;
    return true;
}
static bool overlaps(Address a, uint64_t a_size, Address b, uint64_t b_size) {
    return uint64_t(a) < uint64_t(b) + b_size && uint64_t(b) < uint64_t(a) + a_size;
}
static bool target_range_mapped(MemState &mem, Address base, uint64_t footprint) {
    const std::lock_guard lock(mem.generation_mutex);
    return is_valid_addr_range(mem, base, uint64_t(base) + footprint);
}

// Before a transfer touches guest bytes: pending draws read memory from
// before it; without surface sync, rendered targets under the source are
// read back into memory (reconciled with newer guest writes), and so are
// targets under the destination whose texels the
// transfer covers only in part (other texel size or alignment), so the bytes
// it leaves alone are current when refresh_targets uploads whole texels.
static void prepare_transfer(MemState &mem, scene::Writer &out, const TransferImage *source, const TransferImage &dest) {
    if (out.pass_open)
        unsupported("transfer inside a scene");
    GXM_TRACE("transfer %ux%u bpp=%u from=%08x to=%08x\n", dest.width, dest.height, dest.geometry.pixel_bytes,
        source ? source->address : 0, dest.address);
    out.copy_streams(mem);
    if (surface_sync()) return;
    // Local state: read_target suspends the thread, and another thread's
    // transfer may run meanwhile.
    struct Read { uint64_t order; Address base; SurfaceGeometry geometry; uint32_t rendered; bool wrote_guest = false; };
    std::vector<Read> reads;
    auto &targets = rendered_targets();
    for (auto it = targets.begin(); it != targets.end();) {
        const auto current = it++;
        const auto &[base, target] = *current;
        const auto &g = target.geometry;
        const bool under_source = source && overlaps(base, g.footprint(), source->address + source->begin, source->end - source->begin);
        const bool split_texels = overlaps(base, g.footprint(), dest.address + dest.begin, dest.end - dest.begin)
            && (dest.geometry.pixel_bytes != g.pixel_bytes || (dest.address - base) % g.pixel_bytes);
        if (!under_source && !split_texels)
            continue;
        if (!target_range_mapped(mem, base, g.footprint())) {
            targets.erase(current);
            continue;
        }
        reads.push_back({target.render_order, base, g, target.rendered_epoch});
    }
    if (reads.empty())
        return;
    // Newest first. A texel keeps the bytes memory has when the guest wrote
    // its page since the target was rendered; its bytes a newer target of
    // this transfer already stored (`claimed`) keep theirs too. A texel that
    // keeps any byte goes to the GPU copy from memory, so memory and every
    // target agree afterwards.
    std::sort(reads.begin(), reads.end(), [](const Read &a, const Read &b) { return a.order > b.order; });
    // Claimed bytes by 4 KiB page: the targets may lie far apart.
    struct Claims {
        std::unordered_map<uint64_t, std::array<uint8_t, 4096>> pages;
        void claim(uint64_t start, uint64_t size) {
            for (const auto end = start + size; start < end;) {
                const auto stop = std::min(end, (start | 4095) + 1);
                std::fill_n(&at(start), stop - start, 1);
                start = stop;
            }
        }
        uint8_t &at(uint64_t address) {
            auto [page, inserted] = pages.try_emplace(address >> 12);
            if (inserted) page->second.fill(0);
            return page->second[address & 4095];
        }
        bool test(uint64_t address) const {
            const auto page = pages.find(address >> 12);
            return page != pages.end() && page->second[address & 4095];
        }
    } claimed;
    for (auto &read : reads) {
        const auto &g = read.geometry;
        if (all_pages_written(mem, read.base, g.footprint(), read.rendered)) {
            // Later loads and presentation still use this target on the GPU.
            if (&read != &reads.back()) {
                if (g.layout == Layout::Linear && g.stride_px == g.width) {
                    claimed.claim(read.base, g.footprint());
                } else {
                    for (uint32_t y = 0; y < g.height; ++y)
                        for (uint32_t x = 0; x < g.width; ++x)
                            claimed.claim(read.base + g.byte_offset(x, y), g.pixel_bytes);
                }
            }
            write_texels(mem, out, read.base, g, {0, 0, g.width - 1, g.height - 1, g.width * g.height}, nullptr);
            continue;
        }
        if (!submit_scene(out, mem)) // the scenes rendering it, before the read
            unsupported("scene submission failed (see browser log)");
        const auto rows = read_target(mem, {read.base, g});
        std::vector<uint8_t> kept(size_t(g.width) * g.height, 0);
        TexelMarks memory_newer;
        {
            const std::lock_guard mem_guard(mem.generation_mutex);
            require_guest(mem, read.base, g.footprint());
            uint8_t *guest = Ptr<uint8_t>(read.base).get(mem);
            for (uint32_t y = 0; y < g.height; ++y) {
                for (uint32_t x = 0; x < g.width; ++x) {
                    const uint64_t offset = g.byte_offset(x, y), address = read.base + offset;
                    const bool guest_newer = mem_written_since(mem, Address(address), g.pixel_bytes, read.rendered);
                    bool keeps = guest_newer;
                    for (uint32_t byte = 0; byte < g.pixel_bytes; ++byte) {
                        if (guest_newer || claimed.test(address + byte))
                            keeps = true;
                        else {
                            guest[offset + byte] = rows[(size_t(y) * g.width + x) * g.pixel_bytes + byte];
                            read.wrote_guest = true;
                        }
                        if (&read != &reads.back()) claimed.at(address + byte) = 1;
                    }
                    if (keeps) {
                        kept[size_t(y) * g.width + x] = 1;
                        memory_newer.add(x, y);
                    }
                }
            }
        }
        if (memory_newer.count)
            write_texels(mem, out, read.base, g, memory_newer, kept.data());
    }
    // Marked only now: the page epochs above had to show the guest's writes alone.
    for (const auto &read : reads)
        if (read.wrote_guest)
            mem_mark_written(mem, read.base, read.geometry.footprint());
    const uint32_t epoch = advance_write_epoch(mem);
    for (const auto &read : reads)
        rendered_targets()[read.base].rendered_epoch = epoch;
}
// After a transfer wrote `dest`'s rectangle (`written`: which of its texels,
// row by row, when not all): each rendered target over those bytes gets the
// written texels from memory (WRITE_TEXELS: the rectangle around them in the
// target's texel bytes and, unless all of it was written, a mask).
static void refresh_targets(MemState &mem, scene::Writer &out, const TransferImage &dest,
    const uint8_t *written_texels = nullptr) {
    mem_mark_written(mem, dest.address, dest.end);
    const auto &d = dest.geometry;
    auto &targets = rendered_targets();
    for (auto it = targets.begin(); it != targets.end();) {
        const auto current = it++;
        auto &[base, target] = *current;
        const auto &g = target.geometry;
        if (!overlaps(base, g.footprint(), dest.address + dest.begin, dest.end - dest.begin))
            continue;
        if (!target_range_mapped(mem, base, g.footprint())) {
            targets.erase(current);
            continue;
        }
        // Texels of the target a byte of which the transfer wrote.
        static std::vector<uint8_t> written; // kept: no locals with destructors on the command path
        TexelMarks marked;
        uint32_t tx, ty;
        if (!written_texels && g.layout == Layout::Linear && d.layout == Layout::Linear && d.pixel_bytes == g.pixel_bytes
            && d.stride_px == g.stride_px && dest.address + dest.begin >= base
            && g.texel_at(dest.address + dest.begin - base, tx, ty)) {
            // Same rows (a clear of a linear target): the rectangle itself.
            marked.add(tx, ty);
            marked.add(std::min(tx + dest.width, g.width) - 1, std::min(ty + dest.height, g.height) - 1);
            marked.count = (marked.x1 - marked.x0 + 1) * (marked.y1 - marked.y0 + 1);
        } else {
            written.assign(size_t(g.width) * g.height, 0);
            for (uint32_t y = 0; y < g.height; ++y) {
                for (uint32_t x = 0; x < g.width; ++x) {
                    const uint64_t address = uint64_t(base) + g.byte_offset(x, y);
                    // Written when any of its bytes lies in a written
                    // transfer texel (their sizes may differ: RAW64 over RGBA8).
                    bool hit = false;
                    for (uint32_t byte = 0; byte < g.pixel_bytes && !hit; byte += std::min(g.pixel_bytes, d.pixel_bytes)) {
                        if (address + byte < dest.address)
                            continue;
                        const uint64_t offset = address + byte - dest.address;
                        uint32_t dx, dy;
                        hit = d.texel_at(offset - offset % d.pixel_bytes, dx, dy) && dx >= dest.x && dy >= dest.y
                            && dx < dest.x + dest.width && dy < dest.y + dest.height
                            && (!written_texels || written_texels[size_t(dy - dest.y) * dest.width + (dx - dest.x)]);
                    }
                    if (!hit)
                        continue;
                    written[size_t(y) * g.width + x] = 1;
                    marked.add(x, y);
                }
            }
        }
        if (!marked.count)
            continue;
        write_texels(mem, out, base, g, marked, written.data());
        target.rendered_epoch = advance_write_epoch(mem);
    }
}

// renderer/src/transfer.cpp handle_transfer_fill: the fill color's low bytes
// in every texel of the linear rectangle.
static int transfer_fill(MemState &mem, uint32_t color, const SceGxmTransferImage &image, scene::Writer &out) {
    TransferImage dest;
    if (!transfer_image(mem, image, SCE_GXM_TRANSFER_LINEAR, image.width, image.height, dest) || dest.geometry.pixel_bytes > 4)
        return -1;
    prepare_transfer(mem, out, nullptr, dest);
    uint8_t *base = Ptr<uint8_t>(dest.address).get(mem);
    for (uint32_t y = dest.y; y < dest.y + dest.height; ++y)
        for (uint32_t x = dest.x; x < dest.x + dest.width; ++x)
            std::memcpy(base + dest.geometry.byte_offset(x, y), &color, dest.geometry.pixel_bytes);
    refresh_targets(mem, out, dest);
    return 0;
}

// renderer/src/transfer.cpp perform_transfer_copy_impl, with its color keys.
static int transfer_copy(MemState &mem, uint32_t key_value, uint32_t key_mask, SceGxmTransferColorKeyMode mode,
    const SceGxmTransferImage *images, SceGxmTransferType source_type, SceGxmTransferType dest_type, scene::Writer &out) {
    TransferImage source, dest;
    if (images[0].format != images[1].format
        || !transfer_image(mem, images[0], source_type, images[0].width, images[0].height, source)
        || !transfer_image(mem, images[1], dest_type, images[0].width, images[0].height, dest))
        return -1;
    const uint32_t bytes = source.geometry.pixel_bytes;
    if (mode != SCE_GXM_TRANSFER_COLORKEY_NONE && bytes != 4)
        return -1; // desktop keys only 32-bit texels
    prepare_transfer(mem, out, &source, dest);
    const uint8_t *from = Ptr<const uint8_t>(source.address).get(mem);
    uint8_t *to = Ptr<uint8_t>(dest.address).get(mem);
    // Through a copy: the rectangles may overlap in guest memory.
    static std::vector<uint8_t> texels, copied;
    texels.resize(size_t(source.width) * source.height * bytes);
    copied.assign(mode == SCE_GXM_TRANSFER_COLORKEY_NONE ? 0 : size_t(source.width) * source.height, 0);
    for (uint32_t y = 0; y < source.height; ++y)
        for (uint32_t x = 0; x < source.width; ++x)
            std::memcpy(texels.data() + (size_t(y) * source.width + x) * bytes,
                from + source.geometry.byte_offset(source.x + x, source.y + y), bytes);
    for (uint32_t y = 0; y < source.height; ++y) {
        for (uint32_t x = 0; x < source.width; ++x) {
            const uint8_t *texel = texels.data() + (size_t(y) * source.width + x) * bytes;
            if (mode != SCE_GXM_TRANSFER_COLORKEY_NONE) {
                uint32_t value;
                std::memcpy(&value, texel, 4);
                const bool keyed = (value & key_mask) == key_value;
                if (mode == SCE_GXM_TRANSFER_COLORKEY_PASS ? !keyed : keyed)
                    continue;
                copied[size_t(y) * source.width + x] = 1;
            }
            std::memcpy(to + dest.geometry.byte_offset(dest.x + x, dest.y + y), texel, bytes);
        }
    }
    // Keyed-out texels keep what the target holds, which memory may not.
    refresh_targets(mem, out, dest, copied.empty() ? nullptr : copied.data());
    return 0;
}

// renderer/src/transfer.cpp handle_transfer_downscale: each destination texel
// is the average of a 2x2 source block (its SWS_AREA filter), per 8-bit
// channel for U8U8U8U8/U8U8U8 and per 5/6-bit field for U5U6U5.
static int transfer_downscale(MemState &mem, const SceGxmTransferImage &source_image,
    const SceGxmTransferImage &dest_image, scene::Writer &out) {
    TransferImage source, dest;
    const auto format = source_image.format;
    if (format != dest_image.format || source_image.width < 2 || source_image.height < 2
        || (format != SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR && format != SCE_GXM_TRANSFER_FORMAT_U8U8U8_BGR
            && format != SCE_GXM_TRANSFER_FORMAT_U5U6U5_BGR)
        || !transfer_image(mem, source_image, SCE_GXM_TRANSFER_LINEAR, source_image.width / 2 * 2, source_image.height / 2 * 2, source)
        || !transfer_image(mem, dest_image, SCE_GXM_TRANSFER_LINEAR, source_image.width / 2, source_image.height / 2, dest))
        return -1;
    prepare_transfer(mem, out, &source, dest);
    const uint32_t bytes = source.geometry.pixel_bytes;
    const uint8_t *from = Ptr<const uint8_t>(source.address).get(mem);
    uint8_t *to = Ptr<uint8_t>(dest.address).get(mem);
    const auto texel = [&](uint32_t x, uint32_t y) { return from + source.geometry.byte_offset(source.x + x, source.y + y); };
    for (uint32_t y = 0; y < dest.height; ++y) {
        for (uint32_t x = 0; x < dest.width; ++x) {
            const uint8_t *block[4] = {texel(2 * x, 2 * y), texel(2 * x + 1, 2 * y), texel(2 * x, 2 * y + 1), texel(2 * x + 1, 2 * y + 1)};
            uint8_t *target = to + dest.geometry.byte_offset(dest.x + x, dest.y + y);
            if (format == SCE_GXM_TRANSFER_FORMAT_U5U6U5_BGR) {
                uint32_t sums[3] = {};
                for (const uint8_t *b : block) {
                    const uint16_t v = uint16_t(b[0] | b[1] << 8);
                    sums[0] += v & 31; sums[1] += (v >> 5) & 63; sums[2] += v >> 11;
                }
                const uint16_t v = uint16_t(((sums[0] + 2) / 4) | ((sums[1] + 2) / 4) << 5 | ((sums[2] + 2) / 4) << 11);
                target[0] = uint8_t(v); target[1] = uint8_t(v >> 8);
            } else {
                for (uint32_t c = 0; c < bytes; ++c)
                    target[c] = uint8_t((block[0][c] + block[1][c] + block[2][c] + block[3][c] + 2) / 4);
            }
        }
    }
    refresh_targets(mem, out, dest);
    return 0;
}

[[gnu::noinline]] static void new_frame(State &state, DisplayState &display, DisplayFrameInfo *frame) {
    const std::lock_guard<std::mutex> guard(display.display_info_mutex);
    display.next_rendered_frame = *frame;
    state.should_display = true;
}
[[noreturn, gnu::noinline]] static void unknown_opcode(Command *cmd, MemState &mem) {
    CommandList rest;
    rest.first = cmd;
    trace_scene(rest, mem);
    unsupported("command opcode not implemented");
}
// A waiter treats -1 as CommandErrorCodePending even after a wakeup.
constexpr int command_failed = static_cast<int>(SCE_GXM_ERROR_DRIVER);
// Guest-visible results of a command list (notifications, sync signals,
// command statuses), published in order once its scene stream was accepted
// and, with surface sync, its rendered surfaces are back in guest memory.
struct Completion {
    enum Kind : uint32_t { Notification, SyncSignal, Status } kind;
    Address address; // notification word or sync object
    uint32_t value;  // notification value or sync timestamp
    int *status;
};
// Keep inline lists ordered through sync waits. The display callback can
// present and signal the sync object without taking gxm_mutex.
struct Submission {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    std::lock_guard<std::recursive_mutex> lock{gxm_mutex};
#endif
    std::vector<Completion> completions;
    std::vector<SurfaceReadback> readbacks;
    int result = 0;
};
[[gnu::noinline]] static void publish(MemState &mem, scene::Writer &out, Submission &sub) {
    if (gxm_failed.load(std::memory_order_acquire) || !submit_scene(out, mem))
        unsupported("scene submission failed (see browser log)");
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    if (!sub.completions.empty() && !wait_ring_tail(browser::scene_ring.head.load()))
        unsupported("scene acceptance failed (see browser log)");
#endif
    for (const auto &readback : sub.readbacks)
        sync_surface(mem, readback);
    sub.readbacks.clear();
    bool notified = false;
    {
        std::unique_lock<std::mutex> lock(notification_mutex);
        // Presentation can fail independently, including during readback.
        if (gxm_failed.load(std::memory_order_acquire))
            unsupported("GXM failed before publication (see browser log)");
        for (const auto &c : sub.completions) {
            if (c.kind == Completion::Notification) {
                *Ptr<uint32_t>(c.address).get(mem) = c.value;
                notified = true;
            }
        }
    }
    for (auto &c : sub.completions) {
        if (c.kind == Completion::SyncSignal)
            subject_done(Ptr<SceGxmSyncObject>(c.address).get(mem), c.value);
        else if (c.kind == Completion::Status) {
            set_status(c.status, static_cast<int>(c.value));
            c.status = nullptr; // The waiting caller can now leave its stack frame.
        }
    }
    sub.completions.clear();
    if (notified)
        notification_ready.notify_all();
}
static void release_command(Context *ctx, Command *cmd) {
    // A linked deferred list owns its commands across executions.
    if (cmd->flags & Command::FLAG_NO_FREE) return;
    destroy_command_payload(*cmd);
    if (ctx) ctx->free_func(cmd);
    else generic_command_free(cmd);
}
static void fail_commands(Context *ctx, Command *cursor) {
    for (Command *cmd = cursor; cmd; cmd = cmd->next)
        if (cmd->status)
            set_status(cmd->status, command_failed);
    while (cursor) {
        Command *cmd = cursor;
        cursor = cmd->next;
        release_command(ctx, cmd);
    }
}
// Consumes the commands from `cursor` on. It holds no locals with
// destructors and no try: under Emscripten's JS exceptions either would send
// every call below through an invoke_* wrapper, whose 64-bit arguments are
// BigInts allocated per call (the worker's largest garbage source in Limbo).
// An exception leaves `cursor` at the failing command for the caller.
static void consume_commands(State &state, Context *ctx, Command *&cursor, MemState &mem, scene::Writer &out,
    Submission &sub) {
    while (Command *cmd = cursor) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        if (gxm_failed.load(std::memory_order_acquire))
            unsupported("GXM failed while consuming commands (see browser log)");
#endif
        CommandHelper helper(cmd);
        int code = 0;
        if (sub.result == 0) switch (cmd->opcode) {
        case CommandOpcode::SetContext: {
            if (!ctx) unsupported("scene without context");
            auto &web = static_cast<WebContext &>(*ctx);
            auto *target = helper.pop<RenderTarget *>();
            const auto *color = helper.pop<SceGxmColorSurface *>();
            const auto *depth = helper.pop<SceGxmDepthStencilSurface *>();
            ctx->current_render_target = target;
            web.has_surface = false;
            const char *why = "scene without a usable color surface";
            if (!target || !color || color->disabled || !color->width || !color->height
                || color->width > 4096 || color->height > 4096
                || !surface_geometry(*color, web.geometry, why)) {
                skip_draw(why);
                end_pass(out);
                break;
            }
            const bool msaa = target->multisample_mode != SCE_GXM_MULTISAMPLE_NONE;
            if (msaa && color->downscale)
                timing().msaa_down_passes.fetch_add(1, std::memory_order_relaxed);
            web.samples = msaa && !color->downscale ? 2 : 1;
            web.downscale = !msaa && color->downscale ? 2 : 1;
            web.internal_scale = surface_scale(color->width, color->height, web.downscale);
            web.record.color_surface = *color;
            web.has_surface = true;
            web.has_depth_surface = depth && !depth->disabled();
            if (web.has_depth_surface)
                web.depth = *depth;
            web.record.depth_stencil_surface = web.has_depth_surface ? *depth : SceGxmDepthStencilSurface{};
            begin_pass(web, out);
            break;
        }
        case CommandOpcode::SetState:
            if (!ctx) unsupported("state without context");
            consume_state(static_cast<WebContext &>(*ctx), helper, mem);
            break;
        case CommandOpcode::Draw:
            if (!ctx) unsupported("draw without context");
            consume_draw(static_cast<WebContext &>(*ctx), helper, mem, out);
            break;
        case CommandOpcode::SyncSurfaceData: {
            // Published after batch acceptance, as the desktop path
            // does (renderer/src/vulkan/scene.cpp signal_notifications).
            const auto vertex = helper.pop<SceGxmNotification>(), fragment = helper.pop<SceGxmNotification>();
            for (const auto &n : {vertex, fragment}) if (n.address)
                require_guest(mem, n.address.address(), sizeof(uint32_t));
            // Surface sync (desktop sync_surface_data): the scene's surface,
            // when it drew anything, is read back before these notifications.
            if (!state.disable_surface_sync && ctx && static_cast<WebContext &>(*ctx).has_surface
                && out.pass_open && out.draws > out.pass_first_draw)
                sub.readbacks.push_back({ctx->record.color_surface.data.address(), static_cast<WebContext &>(*ctx).geometry});
            for (const auto &n : {vertex, fragment}) if (n.address)
                sub.completions.push_back({Completion::Notification, n.address.address(), n.value, nullptr});
            break;
        }
        case CommandOpcode::SignalSyncObject: {
            const auto sync = helper.pop<Ptr<SceGxmSyncObject>>();
            const auto timestamp = helper.pop<uint32_t>();
            if (!sync) unsupported("sync signal without object");
            require_guest(mem, sync.address(), sizeof(SceGxmSyncObject));
            sub.completions.push_back({Completion::SyncSignal, sync.address(), timestamp, nullptr});
            break;
        }
        case CommandOpcode::WaitSyncObject: {
            const auto sync = helper.pop<Ptr<SceGxmSyncObject>>();
            const auto timestamp = helper.pop<uint32_t>();
            if (!sync) unsupported("sync wait without object");
            require_guest(mem, sync.address(), sizeof(SceGxmSyncObject));
            // A signal earlier in this list must be visible to the wait.
            if ((!sub.completions.empty() || out.words.size() > 1) && !out.pass_open)
                publish(mem, out, sub);
            const auto result = wishlist(sync.get(mem), timestamp);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
            // BeginScene waits for the display queue, which stops before the
            // last scene drains. A real failure still prevents publication.
            if (result == SyncWaitResult::Shutdown && static_cast<WebState &>(state).env.display.abort.load()
                && !gxm_failed.load(std::memory_order_acquire))
                break;
#endif
            if (result != SyncWaitResult::Ready)
                sub.result = -1;
            break;
        }
        case CommandOpcode::NewFrame: {
            auto *frame = helper.pop<DisplayFrameInfo *>();
            auto *display = helper.pop<DisplayState *>();
            helper.pop<Context *>();
            if (!display) unsupported("new frame without display state");
            if (frame)
                new_frame(state, *display, frame);
            break;
        }
        case CommandOpcode::Nop:
            // sceGxmFinish orders command lists without a GPU completion fence.
            code = helper.pop<int>();
            break;
        case CommandOpcode::TransferFill: {
            const uint32_t color = helper.pop<uint32_t>();
            const auto *d = helper.pop<const SceGxmTransferImage *>();
            sub.result = transfer_fill(mem, color, *d, out);
            break;
        }
        case CommandOpcode::TransferCopy: {
            const uint32_t key_value = helper.pop<uint32_t>(), key_mask = helper.pop<uint32_t>();
            const auto key_mode = helper.pop<SceGxmTransferColorKeyMode>();
            const auto *images = helper.pop<const SceGxmTransferImage *>();
            const auto source_type = helper.pop<SceGxmTransferType>(), dest_type = helper.pop<SceGxmTransferType>();
            sub.result = transfer_copy(mem, key_value, key_mask, key_mode, images, source_type, dest_type, out);
            break;
        }
        case CommandOpcode::TransferDownscale: {
            const auto *source = helper.pop<const SceGxmTransferImage *>();
            const auto *dest = helper.pop<const SceGxmTransferImage *>();
            sub.result = transfer_downscale(mem, *source, *dest, out);
            break;
        }
        case CommandOpcode::SignalNotification: {
            const auto n = helper.pop<SceGxmNotification>();
            if (n.address) {
                if (!is_valid_addr_range(mem, n.address.address(), uint64_t(n.address.address()) + sizeof(uint32_t)))
                    sub.result = -1;
                else
                    sub.completions.push_back({Completion::Notification, n.address.address(), n.value, nullptr});
            }
            break;
        }
        default:
            unknown_opcode(cmd, mem);
        }
        if (sub.result != 0 && !survey_mode())
            unsupported("GXM command failed (see browser log)");
        if (cmd->status)
            sub.completions.push_back({Completion::Status, 0, uint32_t(sub.result == 0 ? code : command_failed), cmd->status});
        cursor = cmd->next;
        release_command(ctx, cmd);
    }
}

static bool needs_write_epoch(const Command *first) {
    if (first->next) return true;
    switch (first->opcode) {
    case CommandOpcode::NewFrame:
    case CommandOpcode::Nop:
    case CommandOpcode::SignalNotification:
    case CommandOpcode::WaitSyncObject:
    case CommandOpcode::SignalSyncObject:
        return false;
    default:
        return true;
    }
}

static void consume_list(State &state, Context *ctx, Command *first, uint32_t epoch) {
    Submission sub;
    if (gxm_failed.load(std::memory_order_acquire))
        return fail_commands(ctx, first);
    auto &web = static_cast<WebState &>(state);
    auto &mem = web.env.mem;
    Command *cursor = first;
    const auto reject = [&] {
        for (const auto &c : sub.completions)
            if (c.status)
                set_status(c.status, command_failed);
        fail_commands(ctx, cursor);
    };
    try {
        const double started = emscripten_get_now();
        if (epoch) {
            texture_cache().epoch = epoch;
            ++texture_cache().check_serial;
        }
        auto &out = scene::writer();
        out.reset();
        while (cursor) {
            try {
                consume_commands(state, ctx, cursor, mem, out, sub);
            } catch (const std::exception &error) {
                if (!survey_mode()) throw;
                if (++survey_counts()[error.what()] == 1)
                    std::printf("[gxm-survey] first: %s\n", error.what());
                Command *failed = cursor;
                if (failed->status)
                    sub.completions.push_back({Completion::Status, 0, uint32_t(sub.result == 0 ? 0 : command_failed), failed->status});
                cursor = failed->next;
                release_command(ctx, failed);
            }
        }
        publish(mem, out, sub);
        add_elapsed(timing().build_us, started);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    } catch (const StaleSurfaceRead &) {
        // Retire this list without publishing stale pixels or failing the new session.
        reject();
#endif
    } catch (...) {
        if (!survey_mode())
            browser::fail_gxm(web.env);
        reject();
        throw;
    }
}

#ifdef __EMSCRIPTEN_SHARED_MEMORY__
// The scene thread: one host thread consumes submitted lists in order.
namespace {
struct QueuedList {
    State *state;
    Context *ctx;
    Command *first;
    uint32_t epoch;
};
struct SceneQueue {
    std::mutex mutex;
    std::condition_variable work, room, idle;
    std::deque<QueuedList> lists;
    bool busy = false;
    bool started = false; // the thread is detached, so not joinable
    size_t inline_active = 0;

    bool is_idle() const { return lists.empty() && !busy && !inline_active; }

    std::unique_lock<std::mutex> wait_idle() {
        std::unique_lock lock(mutex);
        idle.wait(lock, [&] { return is_idle(); });
        return lock;
    }

    void on_completion() {
        if (!is_idle()) return;
        idle.notify_all();
    }
};
SceneQueue &scene_queue() {
    static SceneQueue queue;
    return queue;
}
constexpr size_t kMaxQueuedLists = 2;
void scene_thread_main(SceneQueue &queue) {
    std::unique_lock<std::mutex> lock(queue.mutex);
    for (;;) {
        queue.work.wait(lock, [&] { return !queue.lists.empty(); });
        const QueuedList item = queue.lists.front();
        queue.lists.pop_front();
        queue.busy = true;
        lock.unlock();
        queue.room.notify_all();
        try {
            consume_list(*item.state, item.ctx, item.first, item.epoch);
        } catch (const std::exception &error) {
            std::fprintf(stderr, "[vita3k-web] GXM scene failed: %s\n", error.what());
        } catch (...) {
            std::fprintf(stderr, "[vita3k-web] GXM scene failed with an unknown exception\n");
        }
        lock.lock();
        queue.busy = false;
        queue.on_completion();
    }
}
} // namespace

void drain_scene_queue(EmuEnvState &env) {
    // Keep producers out while borrowing their single ring wait slot.
    auto lock = scene_queue().wait_idle();
    if (env.renderer && !browser::skip_coordinator_call("gxm-submit-v2")
        && !wait_ring_tail(browser::scene_ring.head.load())) {
        lock.unlock();
        browser::fail_gxm(env);
    }
}
#endif

void submit_command_list(State &state, Context *ctx, CommandList &list) {
    if (!list.first) return;
    Command *first = list.first;
    reset_command_list(list);
    if (gxm_failed.load(std::memory_order_acquire)) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        // Freeing a context command advances the oldest slot of its ring.
        // Earlier lists must release their slots first.
        if (ctx) drain_scene_queue(static_cast<WebState &>(state).env);
#endif
        return fail_commands(ctx, first);
    }
    // Guest writes after EndScene must remain visible even if the scene thread
    // hasn't started reading this list yet.
    const uint32_t epoch = needs_write_epoch(first) ? mem_next_write_epoch(static_cast<WebState &>(state).env.mem) : 0;
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    if (async_scenes()) {
        auto &queue = scene_queue();
        {
            std::unique_lock<std::mutex> lock(queue.mutex);
            if (!queue.started) {
                queue.started = true;
                std::thread(scene_thread_main, std::ref(queue)).detach();
            }
            queue.room.wait(lock, [&] { return queue.lists.size() < kMaxQueuedLists; });
            queue.lists.push_back({&state, ctx, first, epoch});
        }
        queue.work.notify_one();
        return;
    }
    // Track active inline consumers for drain_scene_queue without holding
    // scene_queue().mutex across consume_list or WaitSyncObject.
    struct InlineGuard {
        SceneQueue &queue;
        explicit InlineGuard(SceneQueue &q) : queue(q) {
            std::lock_guard<std::mutex> lock(queue.mutex);
            ++queue.inline_active;
        }
        ~InlineGuard() {
            std::lock_guard<std::mutex> lock(queue.mutex);
            --queue.inline_active;
            queue.on_completion();
        }
    };
    const InlineGuard inline_guard(scene_queue());
#endif
    consume_list(state, ctx, first, epoch);
}
int wait_for_status(State &, int *status, int signal, bool equal) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    // The scene thread completes the command later (set_status).
    std::unique_lock<std::mutex> lock(status_mutex);
    status_changed.wait(lock, [&] { return (*status == signal) == equal; });
    return *status;
#else
    if ((*status == signal) != equal) unsupported("uncompleted command");
    return *status;
#endif
}
void finish(State &s, Context *ctx) {
    if (send_single_command(s, ctx, CommandOpcode::Nop, true, 1) < 0)
        unsupported("GXM finish failed (see browser log)");
}
} // namespace renderer

namespace browser {
void gxm_drain_scene_thread() {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    if (async_scenes())
        renderer::scene_queue().wait_idle();
#endif
}

// Presentation hook (vita_display_bridge.cpp): a frame whose base is a GPU
// render target is shown from the GPU; otherwise the caller presents guest
// memory.
bool gxm_present_gpu_target(EmuEnvState &env, uint32_t base) {
    // The scene thread can be waiting for this display callback under gxm_mutex.
    if (!env.gxm.initialized.load(std::memory_order_acquire))
        return false;
    if (gxm_failed.load(std::memory_order_acquire))
        unsupported("GXM already failed (see browser log)");
    int result;
    uint32_t wait_us = 0;
    while ((result = web_gxm_present(base, &wait_us)) == 2) {
        const int capacity = renderer::wait_for_gpu_capacity();
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        if (capacity == kStaleBarrierResult) return false;
#endif
        if (capacity != 0 || gxm_failed.load(std::memory_order_acquire)) {
            fail_gxm(env);
            unsupported("GXM presentation queue failed (see browser log)");
        }
        wait_us = 0;
    }
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    if (result == kStaleBarrierResult) return false;
#endif
    if (wait_us)
        timing().queue_wait_us.fetch_add(wait_us, std::memory_order_relaxed);
    if (result < 0) {
        fail_gxm(env);
        unsupported("GXM presentation failed (see browser log)");
    }
    GXM_TRACE("present %08x %s\n", base, result == 1 ? "gpu" : "guest memory");
    trace_presents.fetch_add(1, std::memory_order_relaxed);
    return result == 1;
}
} // namespace browser
