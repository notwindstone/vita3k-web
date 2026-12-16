// Genuine VitaSDK fixture for GXM color surfaces whose memory is not a plain
// linear image: tiled and swizzled surfaces, downscaled surfaces (rendered at
// twice their size and box-filtered), multisampled render targets, textures
// over rendered surfaces (whole surfaces and rectangles inside them), and
// transfers into and out of rendered surfaces; plus sceCommonDialogUpdate's
// checks with a message dialog open, and packed vertex streams.
//
// Every surface gets the same pattern (red, a green top-left strip, a blue
// bottom-right block), drawn with the repository's color GXP. Results are
// read back with transfer copies, which work with and without surface sync;
// with surface sync the fixture also checks the surfaces' own bytes against
// its tiled and Morton addressing. Exit code 100 (surface sync on) or 101
// (off) is success; anything else names the failed check (see fail()).
#include <psp2/common_dialog.h>
#include <psp2/message_dialog.h>
#include <psp2/gxm.h>
#include <psp2/display.h>
#include <psp2/kernel/sysmem.h>
#include <stddef.h>
#include <string.h>

#include "fixture_shaders.h"

#define RED 0xff0000ffu
#define GREEN 0xff00ff00u
#define BLUE 0xffff0000u
#define YELLOW 0xff00ffffu
#define CYAN 0xffffff00u
#define SENTINEL 0x12345678u

#define ALIGNED __attribute__((aligned(4096)))
static unsigned int scaled[960 * 544] ALIGNED;
static unsigned int linear64[480 * 272] ALIGNED; // 64x64 target, reused as a CPU framebuffer after termination
static unsigned int linear64b[64 * 32] ALIGNED;  // linear 64x32
static unsigned int linear48[48 * 32] ALIGNED;   // linear 48x32
static unsigned int linear32[32 * 64] ALIGNED;   // linear 32x64 or 32x32
static unsigned int tiled64[64 * 64] ALIGNED;    // tiled 64x64
static unsigned int swizzled[32 * 64] ALIGNED;   // swizzled 32x64
static unsigned int downscaled[32 * 32] ALIGNED; // 32x32, rendered as 64x64
static unsigned int msaa_down[32 * 32] ALIGNED;  // 32x32 of a 4x MSAA 32x32 target
static unsigned int msaa_full[64 * 64] ALIGNED;  // 64x64 of a 4x MSAA 32x32 target
static unsigned int keyed[32 * 64] ALIGNED;      // transfer copy source
static unsigned int halves[1024] ALIGNED; // F16x4 16x4 (and an RGBA8 surface 4 bytes in), a page of its own
static unsigned int readback[64 * 64] ALIGNED;   // transfer copy destination

static unsigned char patch_heap[256 * 1024] __attribute__((aligned(16)));
static unsigned patch_used;
static void *patch_alloc(void *user, unsigned size) {
    (void)user;
    size = (size + 15) & ~15u;
    if (size + 16 > sizeof(patch_heap) - patch_used) return 0;
    unsigned char *p = patch_heap + patch_used + 16;
    memcpy(p - 16, &size, sizeof(size));
    patch_used += size + 16;
    return p;
}
static void patch_free(void *user, void *p) {
    (void)user;
    unsigned size;
    memcpy(&size, (unsigned char *)p - 16, sizeof(size));
    memset(p, 0, size);
    if ((unsigned char *)p + size == patch_heap + patch_used)
        patch_used -= size + 16;
}
static unsigned char host[4096] __attribute__((aligned(16)));
static unsigned char vdm[65536] __attribute__((aligned(16)));
static const float identity[16] __attribute__((aligned(16))) = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
static const unsigned short quad[6] __attribute__((aligned(16))) = {0, 1, 2, 0, 2, 3};

// Vertex data is read when the scene is submitted: every draw of a scene
// gets its own slot.
typedef struct { float x, y, z, w, r, g, b, a; } ColorVertex;
typedef struct { float x, y, z, w, u, v; } TexVertex;
static ColorVertex color_slots[32][4] __attribute__((aligned(16)));
// Only stream 8 is active. Its two direct attributes must share WebGPU slot 0.
enum { TEX_STREAM = 8 };
static TexVertex tex_slots[8][4] __attribute__((aligned(16)));
static unsigned color_used, tex_used;

static SceGxmContext *context;
static SceGxmVertexProgram *color_vp, *tex_vp;
static SceGxmFragmentProgram *color_fp, *color_fp_msaa, *color_fp_half, *tex_fp;
static int failed;

static int fail(int code) {
    if (!failed) failed = code;
    return code;
}

// Pixel rectangle -> clip space: the default viewport maps clip y = 1 to row 0.
static void corners(float w, float h, float x0, float y0, float x1, float y1, float out[4][2]) {
    const float cx0 = -1 + 2 * x0 / w, cx1 = -1 + 2 * x1 / w, cy0 = 1 - 2 * y0 / h, cy1 = 1 - 2 * y1 / h;
    out[0][0] = cx0; out[0][1] = cy0;
    out[1][0] = cx0; out[1][1] = cy1;
    out[2][0] = cx1; out[2][1] = cy1;
    out[3][0] = cx1; out[3][1] = cy0;
}
static SceGxmFragmentProgram *next_color_fp; // overrides the color program for one draw
static void color_rect(float w, float h, float x0, float y0, float x1, float y1, unsigned int abgr, int msaa) {
    float c[4][2];
    corners(w, h, x0, y0, x1, y1, c);
    ColorVertex *v = color_slots[color_used++];
    for (int i = 0; i < 4; ++i) {
        v[i].x = c[i][0]; v[i].y = c[i][1]; v[i].z = 0; v[i].w = 1;
        v[i].r = (abgr & 255) / 255.0f; v[i].g = ((abgr >> 8) & 255) / 255.0f;
        v[i].b = ((abgr >> 16) & 255) / 255.0f; v[i].a = (abgr >> 24) / 255.0f;
    }
    sceGxmSetVertexProgram(context, color_vp);
    sceGxmSetFragmentProgram(context, next_color_fp ? next_color_fp : msaa ? color_fp_msaa : color_fp);
    next_color_fp = 0;
    sceGxmSetVertexDefaultUniformBuffer(context, identity);
    sceGxmSetVertexStream(context, 0, v);
    if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, quad, 6)) fail(2);
}
// The pattern, in the drawing's own coordinates (w x h).
static unsigned int pattern(unsigned w, unsigned h, unsigned x, unsigned y) {
    if (x >= w - 8 && y >= h - 16) return BLUE;
    if (x < w / 2 && y < h / 4) return GREEN;
    return RED;
}
static void draw_pattern(float w, float h, int msaa) {
    color_rect(w, h, 0, 0, w, h, RED, msaa);
    color_rect(w, h, 0, 0, w / 2, h / 4, GREEN, msaa);
    color_rect(w, h, w - 8, h - 16, w, h, BLUE, msaa);
}
// The whole texture drawn over the whole w x h surface, texel for pixel.
static void texture_quad(float w, float h, const SceGxmTexture *texture) {
    float c[4][2];
    corners(w, h, 0, 0, w, h, c);
    static const float uv[4][2] = {{0, 0}, {0, 1}, {1, 1}, {1, 0}};
    TexVertex *v = tex_slots[tex_used++];
    for (int i = 0; i < 4; ++i) {
        v[i].x = c[i][0]; v[i].y = c[i][1]; v[i].z = 0; v[i].w = 1;
        v[i].u = uv[i][0]; v[i].v = uv[i][1];
    }
    sceGxmSetVertexProgram(context, tex_vp);
    sceGxmSetFragmentProgram(context, tex_fp);
    sceGxmSetVertexDefaultUniformBuffer(context, identity);
    sceGxmSetVertexStream(context, TEX_STREAM, v);
    if (sceGxmSetFragmentTexture(context, 0, texture)) fail(3);
    if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, quad, 6)) fail(4);
}

static SceGxmRenderTarget *target(unsigned w, unsigned h, SceGxmMultisampleMode msaa) {
    SceGxmRenderTargetParams p;
    memset(&p, 0, sizeof(p));
    p.width = w; p.height = h; p.scenesPerFrame = 1; p.multisampleMode = msaa; p.driverMemBlock = -1;
    SceGxmRenderTarget *rt = 0;
    if (sceGxmCreateRenderTarget(&p, &rt)) fail(5);
    return rt;
}
static void surface(SceGxmColorSurface *s, SceGxmColorSurfaceType type, SceGxmColorSurfaceScaleMode scale,
    unsigned w, unsigned h, unsigned stride, void *data) {
    if (sceGxmColorSurfaceInit(s, SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR, type, scale,
            SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, w, h, stride, data)) fail(6);
}
static void begin(SceGxmRenderTarget *rt, SceGxmColorSurface *s) {
    if (sceGxmBeginScene(context, 0, rt, 0, 0, 0, s, 0)) fail(7);
}
static void end(void) {
    if (sceGxmEndScene(context, 0, 0)) fail(8);
    sceGxmFinish(context);
    color_used = tex_used = 0;
}
static void fill(void *data, unsigned count, unsigned int value) {
    unsigned int *p = data;
    for (unsigned i = 0; i < count; ++i) p[i] = value;
}

// Texel offsets of the surface layouts (as the GPU stores them).
static unsigned tiled_index(unsigned stride, unsigned x, unsigned y) {
    return ((((y >> 5) * (stride >> 5)) + (x >> 5)) << 10) | ((y & 31) << 5) | (x & 31);
}
static unsigned spread(unsigned v) {
    v &= 0xffff;
    v = (v | (v << 8)) & 0x00ff00ff; v = (v | (v << 4)) & 0x0f0f0f0f;
    v = (v | (v << 2)) & 0x33333333; v = (v | (v << 1)) & 0x55555555;
    return v;
}
static unsigned morton_index(unsigned w, unsigned h, unsigned x, unsigned y) {
    const unsigned min = w < h ? w : h;
    unsigned k = 0;
    while ((1u << k) < min) ++k;
    return (((x >> k) | (y >> k)) << (2 * k)) | (spread(x & (min - 1)) << 1) | spread(y & (min - 1));
}

// w x h texels of a surface's memory, through its layout, into `readback`
// (tightly packed). Without surface sync the renderer reads the GPU target
// back for the copy.
static void read_surface(const void *data, SceGxmTransferType type, unsigned x, unsigned y, unsigned w, unsigned h,
    unsigned stride_px) {
    fill(readback, 64 * 64, SENTINEL);
    if (sceGxmTransferCopy(w, h, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
            SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, type, data, x, y, (int)(stride_px * 4),
            SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, readback, 0, 0, (int)(w * 4), 0, 0, 0))
        fail(9);
    sceGxmTransferFinish();
}
static int near(unsigned int a, unsigned int b) {
    for (int c = 0; c < 32; c += 8) {
        const int d = (int)((a >> c) & 255) - (int)((b >> c) & 255);
        if (d < -1 || d > 1) return 0;
    }
    return 1;
}
typedef unsigned int (*Expect)(unsigned x, unsigned y);
static int check(unsigned w, unsigned h, Expect expect, int code) {
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x)
            if (!near(readback[y * w + x], expect(x, y))) return fail(code);
    return 0;
}

static unsigned int p64(unsigned x, unsigned y) { return pattern(64, 64, x, y); }
static unsigned int p64_bottom(unsigned x, unsigned y) { return pattern(64, 64, x, y + 32); }
static unsigned int p3264(unsigned x, unsigned y) { return pattern(32, 64, x, y); }
static unsigned int p3264_bottom(unsigned x, unsigned y) { return pattern(32, 64, x, y + 32); }
static unsigned int p32(unsigned x, unsigned y) { return pattern(32, 32, x, y); }
static unsigned int p32_doubled(unsigned x, unsigned y) { return pattern(32, 32, x / 2, y / 2); }
static unsigned int p64_filled(unsigned x, unsigned y) { return x < 32 && y < 4 ? YELLOW : pattern(64, 64, x, y); }
static unsigned int p64_filled_rect(unsigned x, unsigned y) { return p64_filled(x + 24, y); }
static unsigned int p3264_keyed(unsigned x, unsigned y) {
    return x >= 8 && x < 16 && y >= 40 && y < 48 ? CYAN : pattern(32, 64, x, y);
}
static unsigned int p64_halved(unsigned x, unsigned y) { return pattern(64, 64, 2 * x, 2 * y); }
static unsigned int p64_raw64(unsigned x, unsigned y) { return x < 32 && y < 32 ? YELLOW : pattern(64, 64, x, y); }
static unsigned int p64_cyan_raw(unsigned x, unsigned y) {
    return y < 16 ? CYAN : y >= 32 && x < 32 ? YELLOW : p64(x, y);
}
static unsigned int loaded_rect(unsigned x, unsigned y) {
    if (x >= 16 && x < 32 && y >= 8 && y < 16) return RED;
    return !x && !y ? YELLOW : CYAN;
}
static unsigned int blue_green(unsigned x, unsigned y) { (void)y; return x < 32 ? BLUE : GREEN; }
static unsigned int all_blue(unsigned x, unsigned y) { (void)x; (void)y; return BLUE; }
static unsigned int all_cyan(unsigned x, unsigned y) { (void)x; (void)y; return CYAN; }
static unsigned int p64_cyan_top(unsigned x, unsigned y) { return y < 16 ? CYAN : pattern(64, 64, x, y); }
static unsigned int green_split(unsigned x, unsigned y) { return x == 0 && y == 0 ? (GREEN & 0xffff0000u) | 0xabcd : GREEN; }
static unsigned int blue_marked(unsigned x, unsigned y) { return x == 0 && y == 8 ? YELLOW : BLUE; }
static unsigned int blue_middle(unsigned x, unsigned y) { (void)x; return y >= 8 && y < 40 ? BLUE : RED; }
// 32-bit words of a row: F16x4 texels (two words each) where the RGBA8
// surface (words 1..16) did not overwrite them.
static unsigned int halves_then_green(unsigned x, unsigned y) {
    (void)y;
    if (x >= 1 && x <= 16) return GREEN;
    return x % 2 ? 0x3c003c00u : 0x00003c00u;
}
// The downscaled surface: the pattern at 64x64 plus a two-pixel blue column
// at render x 31..32, box-filtered to 32x32: texels 15 and 16 mix it with
// their other render column.
static unsigned int mix(unsigned int a, unsigned int b) {
    unsigned int out = 0;
    for (int c = 0; c < 32; c += 8) out |= (((((a >> c) & 255) + ((b >> c) & 255) + 1) / 2) & 255) << c;
    return out;
}
static unsigned int down(unsigned x, unsigned y) {
    const unsigned rx = 2 * x, ry = 2 * y;
    unsigned int left = pattern(64, 64, rx, ry), right = pattern(64, 64, rx + 1, ry);
    if (rx == 30) right = BLUE;
    if (rx == 32) left = BLUE;
    return mix(left, right);
}
static unsigned int down_filled(unsigned x, unsigned y) { return y < 4 ? CYAN : down(x, y); }

#ifdef THREADED_SCENES
typedef struct {
    SceGxmShaderPatcher *patcher;
    SceGxmVertexProgram *vp;
    SceGxmRenderTarget *target;
    SceGxmColorSurface *surface;
    SceGxmSyncObject *sync;
} CallbackDraw;
static int callback_result;
static void release_in_display(const void *data) {
    const CallbackDraw *draw = data;
    // The scene cannot pass WaitSyncObject until this callback returns.
    if (sceGxmBeginScene(context, 0, draw->target, 0, 0, draw->sync, draw->surface, 0)) return;
    sceGxmSetVertexProgram(context, draw->vp);
    static const unsigned short indices[] = {127, 32767, 65535};
    if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, indices, 3)
        || sceGxmEndScene(context, 0, 0)) return;
    // An unrelated last reference, then the very program still queued.
    if (sceGxmShaderPatcherReleaseFragmentProgram(draw->patcher, tex_fp)
        || sceGxmShaderPatcherReleaseVertexProgram(draw->patcher, draw->vp)) return;
    callback_result = 1;
}
#endif

int main(void) {
    SceGxmInitializeParams params;
    memset(&params, 0, sizeof(params));
    params.parameterBufferSize = 256 * 1024;
#ifdef THREADED_SCENES
    params.displayQueueMaxPendingCount = 1;
    params.displayQueueCallbackDataSize = sizeof(CallbackDraw);
    params.displayQueueCallback = release_in_display;
#endif
    if (sceGxmInitialize(&params)) return 10;
    SceGxmContextParams cp;
    memset(&cp, 0, sizeof(cp));
    cp.hostMem = host; cp.hostMemSize = sizeof(host);
    cp.vdmRingBufferMem = vdm; cp.vdmRingBufferMemSize = sizeof(vdm);
    if (sceGxmCreateContext(&cp, &context)) return 11;

    SceGxmShaderPatcherParams pp;
    memset(&pp, 0, sizeof(pp));
    pp.hostAllocCallback = patch_alloc; pp.hostFreeCallback = patch_free;
    SceGxmShaderPatcher *patcher;
    if (sceGxmShaderPatcherCreate(&pp, &patcher)) return 12;
    SceGxmShaderPatcherId cv, cf, tv, tf;
    const SceGxmProgram *cvp = (const SceGxmProgram *)color_v, *tvp = (const SceGxmProgram *)texture_v;
    if (sceGxmShaderPatcherRegisterProgram(patcher, cvp, &cv) || sceGxmShaderPatcherRegisterProgram(patcher, (const SceGxmProgram *)color_f, &cf)
        || sceGxmShaderPatcherRegisterProgram(patcher, tvp, &tv) || sceGxmShaderPatcherRegisterProgram(patcher, (const SceGxmProgram *)texture_f, &tf))
        return 13;
    SceGxmVertexAttribute attrs[2];
    memset(attrs, 0, sizeof(attrs));
    attrs[0].format = attrs[1].format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
    attrs[0].componentCount = attrs[1].componentCount = 4;
    attrs[0].regIndex = sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(cvp, "aPosition"));
    attrs[1].regIndex = sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(cvp, "aColor"));
    attrs[1].offset = 16;
    SceGxmVertexStream stream = {sizeof(ColorVertex), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
    if (sceGxmShaderPatcherCreateVertexProgram(patcher, cv, attrs, 2, &stream, 1, &color_vp)) return 14;
    if (sceGxmShaderPatcherCreateFragmentProgram(patcher, cf, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_NONE, 0, cvp, &color_fp)) return 15;
    if (sceGxmShaderPatcherCreateFragmentProgram(patcher, cf, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_4X, 0, cvp, &color_fp_msaa)) return 16;
    if (sceGxmShaderPatcherCreateFragmentProgram(patcher, cf, SCE_GXM_OUTPUT_REGISTER_FORMAT_HALF4,
            SCE_GXM_MULTISAMPLE_NONE, 0, cvp, &color_fp_half)) return 19;
    attrs[0].regIndex = sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(tvp, "aPosition"));
    attrs[1].regIndex = sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(tvp, "aTexcoord"));
    attrs[1].componentCount = 2;
    attrs[0].streamIndex = attrs[1].streamIndex = TEX_STREAM;
    SceGxmVertexStream tex_streams[TEX_STREAM + 1] = {
        [TEX_STREAM] = {sizeof(TexVertex), SCE_GXM_INDEX_SOURCE_INDEX_16BIT}};
    if (sceGxmShaderPatcherCreateVertexProgram(patcher, tv, attrs, 2, tex_streams, TEX_STREAM + 1, &tex_vp)) return 17;
    if (sceGxmShaderPatcherCreateFragmentProgram(patcher, tf, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_NONE, 0, tvp, &tex_fp)) return 18;

    SceGxmRenderTarget *rt64 = target(64, 64, SCE_GXM_MULTISAMPLE_NONE), *rt6432 = target(64, 32, SCE_GXM_MULTISAMPLE_NONE),
                       *rt4832 = target(48, 32, SCE_GXM_MULTISAMPLE_NONE), *rt3264 = target(32, 64, SCE_GXM_MULTISAMPLE_NONE),
                       *rt32 = target(32, 32, SCE_GXM_MULTISAMPLE_NONE), *rt32msaa = target(32, 32, SCE_GXM_MULTISAMPLE_4X);
    if (failed) return failed;
    SceGxmColorSurface s_linear64, s_linear64b, s_linear48, s_linear3264, s_linear32, s_tiled, s_swizzled, s_down,
        s_msaa_down, s_msaa_full;
    surface(&s_linear64, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 64, 64, 64, linear64);
    surface(&s_linear64b, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 64, 32, 64, linear64b);
    surface(&s_linear48, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 48, 32, 48, linear48);
    surface(&s_linear3264, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 32, 64, 32, linear32);
    surface(&s_linear32, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 32, 32, 32, linear32);
    surface(&s_tiled, SCE_GXM_COLOR_SURFACE_TILED, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 64, 64, 64, tiled64);
    surface(&s_swizzled, SCE_GXM_COLOR_SURFACE_SWIZZLED, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 32, 64, 32, swizzled);
    surface(&s_down, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE, 32, 32, 32, downscaled);
    surface(&s_msaa_down, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE, 32, 32, 32, msaa_down);
    surface(&s_msaa_full, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 64, 64, 64, msaa_full);
    if (failed) return failed;

    // 1. The pattern into every kind of surface.
    fill(linear64, 64 * 64, SENTINEL);
    fill(tiled64, 64 * 64, SENTINEL);
    fill(swizzled, 32 * 64, SENTINEL);
    begin(rt64, &s_linear64); draw_pattern(64, 64, 0); end();
    const int sync = linear64[0] != SENTINEL;
    begin(rt64, &s_tiled); draw_pattern(64, 64, 0); end();
    begin(rt3264, &s_swizzled); draw_pattern(32, 64, 0); end();
    begin(rt64, &s_down); draw_pattern(64, 64, 0); color_rect(64, 64, 31, 0, 33, 64, BLUE, 0); end();
    begin(rt32msaa, &s_msaa_down); draw_pattern(32, 32, 1); end();
    begin(rt32msaa, &s_msaa_full); draw_pattern(32, 32, 1); end();
    if (failed) return failed;

    // 2. With surface sync, each surface's own bytes, in its layout.
    if (sync) {
        for (unsigned y = 0; y < 64; ++y)
            for (unsigned x = 0; x < 64; ++x) {
                if (linear64[y * 64 + x] != pattern(64, 64, x, y)) return 20;
                if (tiled64[tiled_index(64, x, y)] != pattern(64, 64, x, y)) return 21;
                if (msaa_full[y * 64 + x] != pattern(32, 32, x / 2, y / 2)) return 22;
            }
        for (unsigned y = 0; y < 64; ++y)
            for (unsigned x = 0; x < 32; ++x)
                if (swizzled[morton_index(32, 64, x, y)] != pattern(32, 64, x, y)) return 23;
        for (unsigned y = 0; y < 32; ++y)
            for (unsigned x = 0; x < 32; ++x) {
                if (!near(downscaled[y * 32 + x], down(x, y))) return 24;
                if (msaa_down[y * 32 + x] != pattern(32, 32, x, y)) return 25;
            }
    }

    // 3. The same through transfer copies (read back from the GPU without sync).
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, p64, 30)) return failed;
    read_surface(tiled64, SCE_GXM_TRANSFER_TILED, 0, 0, 64, 64, 64);
    if (check(64, 64, p64, 31)) return failed;
    read_surface(swizzled, SCE_GXM_TRANSFER_SWIZZLED, 0, 0, 32, 64, 32);
    if (check(32, 64, p3264, 32)) return failed;
    read_surface(downscaled, SCE_GXM_TRANSFER_LINEAR, 0, 0, 32, 32, 32);
    if (check(32, 32, down, 33)) return failed;
    read_surface(msaa_down, SCE_GXM_TRANSFER_LINEAR, 0, 0, 32, 32, 32);
    if (check(32, 32, p32, 34)) return failed;
    read_surface(msaa_full, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, p32_doubled, 35)) return failed;

    // 4. Textures over rendered surfaces, drawn texel for pixel into linear ones.
    SceGxmTexture t;
    if (sceGxmTextureInitTiled(&t, tiled64, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 64, 64, 1)) return 40;
    begin(rt64, &s_linear64); texture_quad(64, 64, &t); end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, p64, 41)) return failed;
    // The second row of tiles.
    if (sceGxmTextureInitTiled(&t, tiled64 + 32 * 64, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 64, 32, 1)) return 42;
    begin(rt6432, &s_linear64b); texture_quad(64, 32, &t); end();
    read_surface(linear64b, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 32, 64);
    if (check(64, 32, p64_bottom, 43)) return failed;
    if (sceGxmTextureInitSwizzled(&t, swizzled, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 32, 64, 1)) return 44;
    begin(rt3264, &s_linear3264); texture_quad(32, 64, &t); end();
    read_surface(linear32, SCE_GXM_TRANSFER_LINEAR, 0, 0, 32, 64, 32);
    if (check(32, 64, p3264, 45)) return failed;
    // The second 32x32 Morton block: the lower square.
    if (sceGxmTextureInitSwizzled(&t, swizzled + 32 * 32, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 32, 32, 1)) return 46;
    begin(rt32, &s_linear32); texture_quad(32, 32, &t); end();
    read_surface(linear32, SCE_GXM_TRANSFER_LINEAR, 0, 0, 32, 32, 32);
    if (check(32, 32, p3264_bottom, 47)) return failed;
    // A downscaled surface is sampled as its guest texels (the filtered image).
    if (sceGxmTextureInitLinear(&t, downscaled, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 32, 32, 1)) return 48;
    begin(rt32, &s_linear32); texture_quad(32, 32, &t); end();
    read_surface(linear32, SCE_GXM_TRANSFER_LINEAR, 0, 0, 32, 32, 32);
    if (check(32, 32, down, 49)) return failed;

    // 5. Linear rectangles: a 48x32 strided texture at the surface base is
    // that rectangle, not the whole surface; a linear texture of the same
    // pitch inside it starts at its row.
    begin(rt64, &s_linear64); draw_pattern(64, 64, 0); end();
    if (sceGxmTextureInitLinearStrided(&t, linear64, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 48, 32, 64 * 4)) return 50;
    begin(rt4832, &s_linear48); texture_quad(48, 32, &t); end();
    read_surface(linear48, SCE_GXM_TRANSFER_LINEAR, 0, 0, 48, 32, 48);
    if (check(48, 32, p64, 51)) return failed;
    if (sceGxmTextureInitLinear(&t, linear64 + 32 * 64, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 64, 32, 1)) return 52;
    begin(rt6432, &s_linear64b); texture_quad(64, 32, &t); end();
    read_surface(linear64b, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 32, 64);
    if (check(64, 32, p64_bottom, 53)) return failed;

    // 6. Transfers into rendered surfaces reach their GPU copies.
    // A linear fill over the tiled surface's first 512 bytes: texels 0..127,
    // the first four rows of its first tile.
    if (sceGxmTransferFill(YELLOW, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, tiled64, 0, 0, 64, 2, 64 * 4, 0, 0, 0)) return 60;
    sceGxmTransferFinish();
    if (sceGxmTextureInitTiled(&t, tiled64, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 64, 64, 1)) return 61;
    begin(rt64, &s_linear64); texture_quad(64, 64, &t); end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, p64_filled, 62)) return failed;
    // A rectangle of the tiled surface across its tile boundary.
    read_surface(tiled64, SCE_GXM_TRANSFER_TILED, 24, 0, 16, 8, 64);
    if (check(16, 8, p64_filled_rect, 63)) return failed;
    // A color-keyed copy into the swizzled surface: only the cyan texels.
    fill(keyed, 32 * 64, 0);
    for (unsigned y = 40; y < 48; ++y)
        for (unsigned x = 8; x < 16; ++x) keyed[y * 32 + x] = CYAN;
    if (sceGxmTransferCopy(32, 64, 0, 0xffffffffu, SCE_GXM_TRANSFER_COLORKEY_REJECT,
            SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, keyed, 0, 0, 32 * 4,
            SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_SWIZZLED, swizzled, 0, 0, 32 * 4, 0, 0, 0)) return 64;
    sceGxmTransferFinish();
    if (sceGxmTextureInitSwizzled(&t, swizzled, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 32, 64, 1)) return 65;
    begin(rt3264, &s_linear3264); texture_quad(32, 64, &t); end();
    read_surface(linear32, SCE_GXM_TRANSFER_LINEAR, 0, 0, 32, 64, 32);
    if (check(32, 64, p3264_keyed, 66)) return failed;
    // A fill over a downscaled surface's first four rows.
    if (sceGxmTransferFill(CYAN, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, downscaled, 0, 0, 32, 4, 32 * 4, 0, 0, 0)) return 67;
    sceGxmTransferFinish();
    if (sceGxmTextureInitLinear(&t, downscaled, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 32, 32, 1)) return 68;
    begin(rt32, &s_linear32); texture_quad(32, 32, &t); end();
    read_surface(linear32, SCE_GXM_TRANSFER_LINEAR, 0, 0, 32, 32, 32);
    if (check(32, 32, down_filled, 69)) return failed;
    // A 2x2 box downscale of a rendered surface into plain memory.
    begin(rt64, &s_linear64); draw_pattern(64, 64, 0); end();
    fill(readback, 64 * 64, SENTINEL);
    if (sceGxmTransferDownscale(SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, linear64, 0, 0, 64, 64, 64 * 4,
            SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, readback, 0, 0, 32 * 4, 0, 0, 0)) return 70;
    sceGxmTransferFinish();
    if (check(32, 32, p64_halved, 71)) return failed;

    // A RAW64 copy (16x32 texels: 32x32 RGBA8 texels) over the rendered
    // surface: every texel it covers, not every other column, reaches the
    // GPU copy, sampled into a second 64x64 surface.
    fill(keyed, 32 * 64, YELLOW);
    if (sceGxmTransferCopy(16, 32, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
            SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_LINEAR, keyed, 0, 0, 16 * 8,
            SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_LINEAR, linear64, 0, 0, 64 * 4, 0, 0, 0)) return 72;
    sceGxmTransferFinish();
    SceGxmColorSurface s_scratch64;
    surface(&s_scratch64, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 64, 64, 64, msaa_full);
    if (sceGxmTextureInitLinear(&t, linear64, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 64, 64, 1)) return 73;
    begin(rt64, &s_scratch64); texture_quad(64, 64, &t); end();
    read_surface(msaa_full, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, p64_raw64, 74)) return failed;
    // Guest writes after rendering are newer than the GPU copy: a transfer
    // reads them, not the rendered pixels.
    begin(rt64, &s_linear64); draw_pattern(64, 64, 0); end();
    fill(linear64, 64 * 64, CYAN);
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, all_cyan, 75)) return failed;
    // A subrect refresh must not resurrect the old GPU pixels on the
    // other pages of the fully overwritten target.
    if (sceGxmTransferFill(YELLOW, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, linear64, 0, 0, 1, 1, 64 * 4, 0, 0, 0)) return 180;
    sceGxmTransferFinish();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 63, 64);
    if (readback[0] != YELLOW || readback[64 * 63 - 1] != CYAN) return 181;

    // Only the first 16 rows (one 4 KiB page) rewritten by the guest: a
    // transfer of the whole surface sees them and the rendered rest, and the
    // surface keeps both, in memory and in its GPU copy.
    begin(rt64, &s_linear64); draw_pattern(64, 64, 0); end();
    fill(linear64, 16 * 64, CYAN);
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, p64_cyan_top, 76)) return failed;
    for (unsigned i = 0; i < 64 * 64; ++i)
        if (linear64[i] != p64_cyan_top(i % 64, i / 64)) return 77;
    if (sceGxmTextureInitLinear(&t, linear64, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 64, 64, 1)) return 78;
    begin(rt64, &s_scratch64); texture_quad(64, 64, &t); end();
    read_surface(msaa_full, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, p64_cyan_top, 79)) return failed;
    // A different transfer texel size reconciles the target before the copy.
    begin(rt64, &s_linear64); draw_pattern(64, 64, 0); end();
    fill(linear64, 16 * 64, CYAN);
    if (sceGxmTransferCopy(16, 32, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
            SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_LINEAR, keyed, 0, 0, 16 * 8,
            SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_LINEAR, linear64, 0, 32, 64 * 4, 0, 0, 0)) return 182;
    sceGxmTransferFinish();
    if (!sync) {
        begin(rt64, &s_scratch64); texture_quad(64, 64, &t); end();
        read_surface(msaa_full, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
        if (check(64, 64, p64_cyan_raw, 183)) return failed;
    }
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, p64_cyan_raw, 184)) return failed;
    // A fully rejected copy changes no pixels. A subsequent one-pixel
    // fill must not upload the stale guest bytes around it.
    begin(rt6432, &s_linear64b); color_rect(64, 32, 0, 0, 64, 32, BLUE, 0); end();
    if (sceGxmTransferCopy(64, 32, YELLOW, 0xffffffffu, SCE_GXM_TRANSFER_COLORKEY_REJECT,
            SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, keyed, 0, 0, 64 * 4,
            SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, SCE_GXM_TRANSFER_LINEAR, linear64b, 0, 0, 64 * 4, 0, 0, 0)) return 199;
    if (sceGxmTransferFill(YELLOW, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, linear64b, 0, 0, 1, 1, 64 * 4, 0, 0, 0)) return 200;
    sceGxmTransferFinish();
    read_surface(linear64b, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 32, 64);
    for (unsigned i = 0; i < 64 * 32; ++i)
        if (readback[i] != (i ? BLUE : YELLOW)) return 201;

    // A 16-bit fill into the lower half of an RGBA8 texel of a surface whose
    // GPU copy is newer than memory (which holds cyan there without surface
    // sync): the upper half keeps the rendered green bytes.
    begin(rt64, &s_linear64); color_rect(64, 64, 0, 0, 64, 64, GREEN, 0); end();
    if (sceGxmTransferFill(0xabcd, SCE_GXM_TRANSFER_FORMAT_U5U6U5_BGR, linear64, 0, 0, 1, 1, 64 * 4, 0, 0, 0)) return 82;
    sceGxmTransferFinish();
    begin(rt64, &s_scratch64); texture_quad(64, 64, &t); end();
    read_surface(msaa_full, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, green_split, 83)) return failed;
    SceGxmColorSurface s_lower;
    surface(&s_lower, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 64, 32, 64, linear64 + 32 * 64);
    // Reading only the top of a fully replaced surface must not mark the
    // bottom pages as guest writes after the smaller red pass.
    begin(rt64, &s_linear64); color_rect(64, 64, 0, 0, 64, 64, BLUE, 0); end();
    fill(linear64, 64 * 64, CYAN);
    begin(rt6432, &s_lower); color_rect(64, 32, 0, 0, 64, 32, RED, 0); end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 16, 64);
    if (readback[0] != CYAN) return 188;
    read_surface(linear64 + 32 * 64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 32, 64);
    for (unsigned i = 0; i < 64 * 32; ++i)
        if (readback[i] != RED) return 189;

    // A dirty upper page and a fill there do not involve the lower
    // target. Reading the larger target here would overwrite the red rows.
    begin(rt64, &s_linear64); color_rect(64, 64, 0, 0, 64, 64, BLUE, 0); end();
    begin(rt6432, &s_lower); color_rect(64, 32, 0, 0, 64, 32, RED, 0); end();
    fill(linear64, 64 * 16, CYAN);
    if (sceGxmTransferFill(YELLOW, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, linear64, 0, 0, 1, 1, 64 * 4, 0, 0, 0)) return 203;
    sceGxmTransferFinish();
    read_surface(linear64 + 32 * 64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 32, 64);
    for (unsigned i = 0; i < 64 * 32; ++i)
        if (readback[i] != RED) return 204;

    // Two targets over the same rows: the later one (blue, 64x32 at row 32 of
    // the red 64x64 one) is what a texture over those rows shows, also after
    // a transfer wrote one texel both share.
    begin(rt64, &s_linear64); color_rect(64, 64, 0, 0, 64, 64, RED, 0); end();
    begin(rt6432, &s_lower); color_rect(64, 32, 0, 0, 64, 32, BLUE, 0); end();
    if (sceGxmTransferFill(YELLOW, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, linear64, 0, 40, 1, 1, 64 * 4, 0, 0, 0)) return 84;
    sceGxmTransferFinish();
    if (sceGxmTextureInitLinear(&t, linear64 + 32 * 64, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 64, 32, 1)) return 85;
    begin(rt6432, &s_linear64b); texture_quad(64, 32, &t); end();
    read_surface(linear64b, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 32, 64);
    if (check(64, 32, blue_marked, 86)) return failed;
    // A transfer reading those shared rows sees the later render too, and
    // leaves it in the later target.
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 32, 64, 32, 64);
    if (check(64, 32, blue_marked, 87)) return failed;
    begin(rt6432, &s_linear64b); texture_quad(64, 32, &t); end();
    read_surface(linear64b, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 32, 64);
    if (check(64, 32, blue_marked, 88)) return failed;
    // The same with the later target starting mid-page (row 8): only its
    // rows turn blue, in memory and in the earlier target's GPU copy.
    begin(rt64, &s_linear64); color_rect(64, 64, 0, 0, 64, 64, RED, 0); end();
    SceGxmColorSurface s_middle;
    surface(&s_middle, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 64, 32, 64, linear64 + 8 * 64);
    begin(rt6432, &s_middle); color_rect(64, 32, 0, 0, 64, 32, BLUE, 0); end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, blue_middle, 89)) return failed;
    if (sceGxmTextureInitLinear(&t, linear64, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 64, 64, 1)) return 90;
    begin(rt64, &s_scratch64); texture_quad(64, 64, &t); end();
    read_surface(msaa_full, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, blue_middle, 91)) return failed;

    // An F16x4 surface under an RGBA8 one starting 4 bytes in (its rows the
    // same 128 bytes): a transfer over both keeps, per byte, the later
    // RGBA8 render where they overlap, even inside one F16x4 texel.
    SceGxmColorSurface s_half, s_quarter;
    if (sceGxmColorSurfaceInit(&s_half, SCE_GXM_COLOR_FORMAT_F16F16F16F16_ABGR, SCE_GXM_COLOR_SURFACE_LINEAR,
            SCE_GXM_COLOR_SURFACE_SCALE_NONE, SCE_GXM_OUTPUT_REGISTER_SIZE_64BIT, 16, 4, 16, halves)) return 92;
    surface(&s_quarter, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 16, 4, 32, halves + 1);
    SceGxmRenderTarget *rt164 = target(16, 4, SCE_GXM_MULTISAMPLE_NONE);
    // (1, 0, 1, 1) in half floats: 0x3c00 0x0000 0x3c00 0x3c00.
    begin(rt164, &s_half); next_color_fp = color_fp_half; color_rect(16, 4, 0, 0, 16, 4, 0xffff00ffu, 0); end();
    begin(rt164, &s_quarter); color_rect(16, 4, 0, 0, 16, 4, GREEN, 0); end();
    read_surface(halves, SCE_GXM_TRANSFER_LINEAR, 0, 0, 32, 4, 32);
    if (check(32, 4, halves_then_green, 93)) return failed;

    // The first ordinary draw must restore its identity matrix after a precomputed draw.
    SceGxmPrecomputedDraw precomputed;
    const void *streams_for_draw[1] __attribute__((aligned(16)));
    if (sceGxmPrecomputedDrawInit(&precomputed, color_vp, streams_for_draw)) return 136;
    begin(rt64, &s_linear64);
    color_rect(64, 64, 0, 0, 64, 64, RED, 0);
    const void *red_stream[] = {color_slots[0]};
    if (sceGxmPrecomputedDrawSetAllVertexStreams(&precomputed, red_stream)) return 137;
    sceGxmPrecomputedDrawSetParams(&precomputed, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, quad, 6);
    if (sceGxmDrawPrecomputed(context, &precomputed)) return 138;
    color_rect(64, 64, 0, 0, 64, 64, CYAN, 0);
    end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, all_cyan, 139)) return failed;

    // End on the color programs, then resume the ordinary textured draw
    // without rebinding either stage, or rebinding just one.
    SceGxmPrecomputedVertexState vs;
    SceGxmPrecomputedFragmentState fs;
    if (sceGxmPrecomputedVertexStateInit(&vs, color_vp, patch_alloc(0, sceGxmGetPrecomputedVertexStateSize(color_vp)))
        || sceGxmPrecomputedFragmentStateInit(&fs, color_fp, patch_alloc(0, sceGxmGetPrecomputedFragmentStateSize(color_fp)))) return 140;
    sceGxmPrecomputedVertexStateSetDefaultUniformBuffer(&vs, (void *)identity);
    sceGxmSetPrecomputedVertexState(context, &vs);
    sceGxmSetPrecomputedFragmentState(context, &fs);
    static unsigned int cyan[8 * 8] ALIGNED;
    fill(cyan, 8 * 8, CYAN);
    if (sceGxmTextureInitLinear(&t, cyan, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, 8, 8, 1)) return 141;
    for (unsigned rebind = 0; rebind < 3; ++rebind) {
        begin(rt64, &s_linear64);
        texture_quad(64, 64, &t);
        if (sceGxmDrawPrecomputed(context, &precomputed)) return 142;
        end();
        read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
        if (readback[0] != RED) return 143;
        begin(rt64, &s_linear64);
        if (rebind == 1) sceGxmSetVertexProgram(context, tex_vp);
        if (rebind == 2) sceGxmSetFragmentProgram(context, tex_fp);
        if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, quad, 6)) return 144;
        end();
        read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
        if (check(64, 64, all_cyan, 145 + rebind)) return failed;
    }

    // Packed 10/14/18/22-byte streams, as used by P4G room meshes. Draw an
    // indexed cyan quad over red, checking every pixel. The 10-byte case
    // keeps color in a second, aligned stream; 22 bytes includes F32 data
    // whose later vertices are only two-byte aligned. Padding is nonzero
    // so using the wrong stride or component size cannot silently pass.
    for (unsigned stride = 10; stride <= 22; stride += 4) {
        static unsigned char packed[4 * 22] __attribute__((aligned(16)));
        static const float colors[4][4] = {{0, 1, 1, 1}, {0, 1, 1, 1}, {0, 1, 1, 1}, {0, 1, 1, 1}};
        static const float positions[4][4] = {{-1, 1, 0, 1}, {-1, -1, 0, 1}, {1, -1, 0, 1}, {1, 1, 0, 1}};
        const unsigned position_size = stride == 22 ? 16 : 8;
        memset(packed, 0xa5, sizeof(packed));
        for (unsigned v = 0; v < 4; ++v) {
            unsigned char *p = packed + v * stride;
            if (stride == 22) memcpy(p, positions[v], 16);
            else {
                short pos[4];
                for (unsigned c = 0; c < 4; ++c) pos[c] = (short)(positions[v][c] * 32767);
                memcpy(p, pos, sizeof(pos));
            }
            if (stride == 18) {
                const short color[4] = {0, 32767, 32767, 32767};
                memcpy(p + position_size, color, sizeof(color));
            } else if (stride != 10) {
                const unsigned char color[4] = {0, 255, 255, 255};
                memcpy(p + position_size, color, sizeof(color));
            }
        }
        memset(attrs, 0, sizeof(attrs));
        attrs[0].regIndex = sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(cvp, "aPosition"));
        attrs[1].regIndex = sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(cvp, "aColor"));
        attrs[0].componentCount = attrs[1].componentCount = 4;
        attrs[0].format = stride == 22 ? SCE_GXM_ATTRIBUTE_FORMAT_F32 : SCE_GXM_ATTRIBUTE_FORMAT_S16N;
        attrs[1].format = stride == 10 ? SCE_GXM_ATTRIBUTE_FORMAT_F32
            : stride == 18 ? SCE_GXM_ATTRIBUTE_FORMAT_S16N : SCE_GXM_ATTRIBUTE_FORMAT_U8N;
        attrs[1].streamIndex = stride == 10 ? 1 : 0;
        attrs[1].offset = stride == 10 ? 0 : position_size;
        SceGxmVertexStream streams[2] = {{stride, SCE_GXM_INDEX_SOURCE_INDEX_16BIT},
            {sizeof(colors[0]), SCE_GXM_INDEX_SOURCE_INDEX_16BIT}};
        SceGxmVertexProgram *packed_vp;
        if (sceGxmShaderPatcherCreateVertexProgram(patcher, cv, attrs, 2, streams, stride == 10 ? 2 : 1, &packed_vp)) return 130;
        begin(rt64, &s_linear64);
        color_rect(64, 64, 0, 0, 64, 64, RED, 0);
        sceGxmSetVertexProgram(context, packed_vp);
        sceGxmSetVertexStream(context, 0, packed);
        if (stride == 10) sceGxmSetVertexStream(context, 1, colors);
        if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, quad, 6)) return 131;
        end();
        read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
        if (check(64, 64, all_cyan, 132 + (stride - 10) / 4)) return failed;
        sceGxmShaderPatcherReleaseVertexProgram(patcher, packed_vp);
    }

    // A high-index triangle with a packed stream and a direct color stream.
    // The untouched prefix is zero, so either missing base adjustment loses cyan.
    enum { FIRST = 65533, PACKED_STRIDE = 14 };
    static unsigned char packed_positions[65536][PACKED_STRIDE] __attribute__((aligned(16)));
    static unsigned int direct_colors[65536] __attribute__((aligned(16)));
    static const short triangle[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    static const unsigned short high_indices[] __attribute__((aligned(16))) = {FIRST, FIRST + 1, FIRST + 2};
    for (unsigned i = 0; i < 3; ++i) {
        memcpy(packed_positions[FIRST + i], triangle[i], sizeof(triangle[i]));
        direct_colors[FIRST + i] = CYAN;
    }
    attrs[0].streamIndex = TEX_STREAM;
    attrs[0].format = SCE_GXM_ATTRIBUTE_FORMAT_S16;
    attrs[1].offset = 0;
    attrs[1].format = SCE_GXM_ATTRIBUTE_FORMAT_U8N;
    SceGxmVertexStream high_streams[TEX_STREAM + 1] = {
        [0] = {sizeof(direct_colors[0]), SCE_GXM_INDEX_SOURCE_INDEX_16BIT},
        [TEX_STREAM] = {PACKED_STRIDE, SCE_GXM_INDEX_SOURCE_INDEX_16BIT}};
    SceGxmVertexProgram *high_vp;
    if (sceGxmShaderPatcherCreateVertexProgram(patcher, cv, attrs, 2, high_streams, TEX_STREAM + 1, &high_vp)) return 155;
    begin(rt64, &s_linear64);
    color_rect(64, 64, 0, 0, 64, 64, RED, 0);
    sceGxmSetVertexProgram(context, high_vp);
    sceGxmSetVertexStream(context, TEX_STREAM, packed_positions);
    sceGxmSetVertexStream(context, 0, direct_colors);
    for (unsigned i = 0; i < 128; ++i)
        if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, high_indices, 3)) return 156;
    if (sceGxmEndScene(context, 0, 0)) return 157;
    // Release before Finish so the threaded consumer can still be using the program.
    if (sceGxmShaderPatcherReleaseVertexProgram(patcher, high_vp)) return 158;
    sceGxmFinish(context);
    color_used = 0;
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, all_cyan, 159)) return failed;

    // One 32-byte stream combines a direct color with a scaled position.
    typedef struct { short position[4]; unsigned char padding[20]; unsigned color; } Mixed;
    static Mixed mixed[65536] __attribute__((aligned(16)));
    static unsigned short triples[128][3] __attribute__((aligned(16)));
    attrs[0].streamIndex = 0;
    attrs[1].offset = offsetof(Mixed, color);
    SceGxmVertexStream mixed_stream = {sizeof(Mixed), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
    SceGxmVertexProgram *mixed_vp;
    if (sceGxmShaderPatcherCreateVertexProgram(patcher, cv, attrs, 2, &mixed_stream, 1, &mixed_vp)) return 161;
    // Four overlapping three-vertex ranges form one six-vertex union.
    for (unsigned i = 0; i < 6; ++i) {
        mixed[i].color = i < 3 ? RED : CYAN;
        memcpy(mixed[i].position, triangle[i % 3], sizeof(triangle[0]));
    }
    begin(rt64, &s_linear64);
    sceGxmSetVertexProgram(context, mixed_vp);
    sceGxmSetVertexStream(context, 0, mixed);
    for (unsigned i = 0; i < 4; ++i) {
        for (unsigned j = 0; j < 3; ++j) triples[i][j] = i + j;
        if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, triples[i], 3)) return 162;
    }
    end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, all_cyan, 163)) return failed;

    for (unsigned i = 0; i < 128; ++i) {
        triples[i][0] = i; triples[i][1] = 32767; triples[i][2] = 65535;
        mixed[i].color = i == 127 ? BLUE : RED;
        memcpy(mixed[i].position, triangle[0], sizeof(triangle[0]));
    }
    mixed[32767].color = mixed[65535].color = BLUE;
    memcpy(mixed[32767].position, triangle[1], sizeof(triangle[1]));
    memcpy(mixed[65535].position, triangle[2], sizeof(triangle[2]));
    begin(rt64, &s_linear64);
    for (unsigned i = 0; i < 128; ++i)
        if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, triples[i], 3)) return 164;
    end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, all_blue, 165)) return failed;
#ifdef THREADED_SCENES
    mixed[127].color = mixed[32767].color = mixed[65535].color = CYAN;
    CallbackDraw draw = {patcher, mixed_vp, rt64, &s_linear64, 0};
    if (sceGxmSyncObjectCreate(&draw.sync)
        || sceGxmDisplayQueueAddEntry(draw.sync, draw.sync, &draw) || sceGxmDisplayQueueFinish() || !callback_result) return 166;
    sceGxmFinish(context);
    if (sceGxmSyncObjectDestroy(draw.sync)) return 167;
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, all_cyan, 169)) return failed;
#else
    if (sceGxmShaderPatcherReleaseVertexProgram(patcher, mixed_vp)) return 168;
#endif

    // Both fetches exceed WebGPU's layout limit. The color is constant
    // across vertices, while the position advances by a full guest stride.
    enum { WIDE_STRIDE = 2052, COLOR_OFFSET = 2048 };
    static unsigned char wide[3 * WIDE_STRIDE + 16] __attribute__((aligned(16)));
    static const float constant[COLOR_OFFSET / sizeof(float) + 4] __attribute__((aligned(16))) = {
        [COLOR_OFFSET / sizeof(float)] = 0, 1, 1, 1};
    SceGxmVertexStream wide_streams[] = {{WIDE_STRIDE, SCE_GXM_INDEX_SOURCE_INDEX_16BIT}, {0, SCE_GXM_INDEX_SOURCE_INDEX_16BIT}};
    attrs[0] = (SceGxmVertexAttribute){0, 0, SCE_GXM_ATTRIBUTE_FORMAT_F32, 4,
        sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(cvp, "aPosition"))};
    attrs[1] = (SceGxmVertexAttribute){1, COLOR_OFFSET, SCE_GXM_ATTRIBUTE_FORMAT_F32, 4,
        sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(cvp, "aColor"))};
    SceGxmVertexProgram *wide_vp;
    if (sceGxmShaderPatcherCreateVertexProgram(patcher, cv, attrs, 2, wide_streams, 2, &wide_vp)) return 148;
    begin(rt64, &s_linear64);
    color_rect(64, 64, 0, 0, 64, 64, RED, 0);
    for (unsigned i = 0; i < 4; ++i) memcpy(wide + i * WIDE_STRIDE, &color_slots[0][i], 16);
    sceGxmSetVertexProgram(context, wide_vp);
    sceGxmSetVertexStream(context, 0, wide);
    sceGxmSetVertexStream(context, 1, constant);
    if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, quad, 6)) return 149;
    end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, all_cyan, 150)) return failed;

    // A sparse point index must not expand the constant color or position.
    static const float point[4] __attribute__((aligned(16))) = {-63.0f / 64, 63.0f / 64, 0, 1};
    static const unsigned sparse[] __attribute__((aligned(16))) = {65535, 0x10000000};
    SceGxmVertexStream constant_streams[] = {{0, SCE_GXM_INDEX_SOURCE_INDEX_32BIT}, {0, SCE_GXM_INDEX_SOURCE_INDEX_32BIT}};
    SceGxmVertexProgram *point_vp;
    if (sceGxmShaderPatcherCreateVertexProgram(patcher, cv, attrs, 2, constant_streams, 2, &point_vp)) return 151;
    for (unsigned i = 0; i < 2; ++i) {
        begin(rt64, &s_linear64);
        color_rect(64, 64, 0, 0, 64, 64, RED, 0);
        sceGxmSetVertexProgram(context, point_vp);
        sceGxmSetVertexStream(context, 0, point);
        sceGxmSetVertexStream(context, 1, constant);
        if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_POINTS, SCE_GXM_INDEX_FORMAT_U32, sparse + i, 1)) return 152;
        end();
        read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
        if (readback[0] != CYAN || readback[1] != RED) return 153 + i;
    }

    // A duplicate with all inputs present, then a missing color. Both
    // failures must return the callback slot before the next patch.
    attrs[1].streamIndex = 0;
    attrs[1].offset = offsetof(ColorVertex, r);
    SceGxmVertexAttribute layout[] = {attrs[0], attrs[1], attrs[0]};
    SceGxmVertexStream direct = {sizeof(ColorVertex), SCE_GXM_INDEX_SOURCE_INDEX_32BIT};
    const unsigned before = patch_used;
    SceGxmVertexProgram *a;
    for (int count = 3; count > 0; count -= 2) {
        a = color_vp;
        if (sceGxmShaderPatcherCreateVertexProgram(patcher, cv, layout, count, &direct, 1, &a)
                != (int)SCE_GXM_ERROR_DRIVER || a || patch_used != before) return 170 + count;
    }

    // The full-screen triangle spans more than 16 MiB, but only three
    // direct vertices are used. The extra guest register has no shader input.
    static const unsigned far_indices[] __attribute__((aligned(16))) = {0, 1, 524288};
    static ColorVertex far_vertices[524289] __attribute__((aligned(16)));
    for (unsigned i = 0; i < 3; ++i)
        far_vertices[far_indices[i]] = (ColorVertex){triangle[i][0], triangle[i][1], 0, 1, 0, 0, 1, 1};
    layout[2].regIndex = 15;
    SceGxmBlendInfo blend = {.colorMask = SCE_GXM_COLOR_MASK_ALL};
    SceGxmFragmentProgram *f;
    if (sceGxmShaderPatcherCreateVertexProgram(patcher, cv, layout, 3, &direct, 1, &a)
        || sceGxmShaderPatcherCreateFragmentProgram(patcher, cf, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_NONE, &blend, cvp, &f)) return 174;
    begin(rt64, &s_linear64);
    sceGxmSetVertexProgram(context, a);
    sceGxmSetFragmentProgram(context, f);
    sceGxmSetVertexDefaultUniformBuffer(context, identity);
    sceGxmSetVertexStream(context, 0, far_vertices);
    if (sceGxmDraw(context, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U32, far_indices, 3)) return 175;
    color_rect(64, 64, 32, 0, 64, 64, GREEN, 0);
    if (sceGxmShaderPatcherReleaseFragmentProgram(patcher, f)
        || sceGxmShaderPatcherReleaseVertexProgram(patcher, a) || patch_used != before) return 176;

    // Reoccupy both slots with incompatible state before the list is submitted.
    SceGxmVertexProgram *replacement_vp;
    SceGxmFragmentProgram *replacement_fp;
    layout[0].offset = 16;
    layout[1].offset = 0;
    blend.colorMask = SCE_GXM_COLOR_MASK_NONE;
    if (sceGxmShaderPatcherCreateVertexProgram(patcher, cv, layout, 2, &direct, 1, &replacement_vp)
        || sceGxmShaderPatcherCreateFragmentProgram(patcher, cf, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4,
            SCE_GXM_MULTISAMPLE_NONE, &blend, cvp, &replacement_fp)
        || replacement_vp != a || replacement_fp != f) return 177;
    end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 64);
    if (check(64, 64, blue_green, 178)) return failed;

    // 7. sceCommonDialogUpdate (firmware 3.74 libcdlg). Without a dialog the
    // parameter is not read; with one, the render target is checked and the
    // call must come from outside a scene. The host draws the dialog, so the
    // target's memory is never touched.
    if (sceCommonDialogUpdate(0) != 0) return 120;
    SceMsgDialogUserMessageParam message;
    memset(&message, 0, sizeof(message));
    message.buttonType = SCE_MSG_DIALOG_BUTTON_TYPE_OK;
    message.msg = (const SceChar8 *)"GXM surface fixture";
    SceMsgDialogParam dialog;
    sceMsgDialogParamInit(&dialog);
    dialog.mode = SCE_MSG_DIALOG_MODE_USER_MSG;
    dialog.userMsgParam = &message;
    if (sceMsgDialogInit(&dialog)) return 121;
    if (sceCommonDialogUpdate(0) != (int)SCE_COMMON_DIALOG_ERROR_NULL) return 122;
    SceCommonDialogUpdateParam update;
    memset(&update, 0, sizeof(update));
    update.renderTarget.colorFormat = SCE_GXM_COLOR_FORMAT_A8B8G8R8;
    update.renderTarget.surfaceType = SCE_GXM_COLOR_SURFACE_LINEAR;
    update.renderTarget.width = 960;
    update.renderTarget.height = 544;
    update.renderTarget.strideInPixels = 960;
    update.renderTarget.colorSurfaceData = linear64;
    if (sceCommonDialogUpdate(&update) != 0) return 123;
    begin(rt164, &s_quarter);
    const int within = sceCommonDialogUpdate(&update);
    end();
    if (within != (int)SCE_COMMON_DIALOG_ERROR_WITHIN_SCENE) return 124;
    if (sceCommonDialogUpdate(&update) != 0) return 125;
    update.renderTarget.width = 64;
    update.renderTarget.height = 64;
    update.renderTarget.strideInPixels = 64;
    if (sceCommonDialogUpdate(&update) != (int)SCE_COMMON_DIALOG_ERROR_INVALID_SURFACE_RESOLUTION) return 126;
    if (sceMsgDialogClose() || sceMsgDialogTerm()) return 127;

    if (failed) return failed;
    // The uncached pool starts empty, so freeing and shrinking the first
    // allocation reuses the address without mapping the entire old surface.
    void *large, *small;
    SceUID block = sceKernelAllocMemBlock("surface", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, 16384, 0);
    if (block < 0 || sceKernelGetMemBlockBase(block, &large)) return 190;
    SceGxmColorSurface transient;
    surface(&transient, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 64, 64, 64, large);
    begin(rt64, &transient); color_rect(64, 64, 0, 0, 64, 64, RED, 0); end();
    if (sceKernelFreeMemBlock(block)) return 191;
    block = sceKernelAllocMemBlock("buffer", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, 4096, 0);
    if (block < 0 || sceKernelGetMemBlockBase(block, &small) || small != large) return 192;
    if (sceGxmTransferFill(CYAN, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, small, 0, 0, 64, 16, 64 * 4, 0, 0, 0)) return 193;
    sceGxmTransferFinish();
    for (unsigned i = 0; i < 1024; ++i)
        if (((unsigned int *)small)[i] != CYAN) return 194;
    if (sceKernelFreeMemBlock(block)) return 195;

    if (sync) {
        // At scale 2 the left and right halves are distinct GPU pixels.
        // Replacing the left half again must leave the right half pure red.
        SceGxmRenderTarget *big = target(960, 544, SCE_GXM_MULTISAMPLE_NONE);
        SceGxmColorSurface hires;
        surface(&hires, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 960, 544, 960, scaled);
        begin(big, &hires);
        color_rect(960, 544, 0, 0, 960, 544, RED, 0);
        color_rect(960, 544, 0, 64, 0.5f, 65, BLUE, 0);
        color_rect(960, 544, 1, 64, 2, 65, YELLOW, 0);
        end();
        if (!near(scaled[64 * 960], 0xff800080)) return 196;
        if (sceGxmTransferFill(BLUE, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, scaled, 1, 0, 1, 1, 960 * 4, 0, 0, 0)) return 197;
        sceGxmTransferFinish();
        begin(big, &hires); color_rect(960, 544, 0, 64, 0.5f, 65, GREEN, 0); end();
        if (!near(scaled[64 * 960], 0xff008080) || scaled[0] != RED || scaled[1] != BLUE) return 198;
    }
    if (failed) return failed;
    // The display and a later partial pass must both load the refreshed target.
    SceGxmRenderTarget *screen = target(480, 272, SCE_GXM_MULTISAMPLE_NONE);
    SceGxmColorSurface display;
    surface(&display, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE, 480, 272, 480, linear64);
    begin(screen, &display); color_rect(480, 272, 0, 0, 480, 272, sync ? CYAN : GREEN, 0); end();
    if (!sync) {
        fill(linear64, 480 * 272, CYAN);
        // Reading the overwritten source refreshes the entire GPU target.
        read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 1, 480);
        if (readback[0] != CYAN) return 202;
    }
    if (sceGxmTransferFill(YELLOW, SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR, linear64, 0, 0, 1, 1, 480 * 4, 0, 0, 0)) return 185;
    sceGxmTransferFinish();
    SceDisplayFrameBuf fb = {sizeof(fb), linear64, 480, SCE_DISPLAY_PIXELFORMAT_A8B8G8R8, 480, 272};
    if (sceDisplaySetFrameBuf(&fb, SCE_DISPLAY_SETBUF_NEXTFRAME)) return 186;
    begin(screen, &display); color_rect(480, 272, 16, 8, 32, 16, RED, 0); end();
    read_surface(linear64, SCE_GXM_TRANSFER_LINEAR, 0, 0, 64, 64, 480);
    if (check(64, 64, loaded_rect, 187)) return failed;
    sceGxmDestroyContext(context);
    if (sceGxmTerminate()) return 151;
    if (sceGxmShaderPatcherForceUnregisterProgram(patcher, cv)
        || sceGxmShaderPatcherForceUnregisterProgram(patcher, cf)
        || sceGxmShaderPatcherForceUnregisterProgram(patcher, tv)
        || sceGxmShaderPatcherForceUnregisterProgram(patcher, tf)
        || sceGxmShaderPatcherDestroy(patcher)) return 160;
    fill(linear64, 480 * 272, YELLOW);
    if (sceDisplaySetFrameBuf(&fb, SCE_DISPLAY_SETBUF_NEXTFRAME)) return 152;
    return sync ? 100 : 101;
}
