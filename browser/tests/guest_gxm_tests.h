// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "gxm_webgpu_program.h"
#include "guest_sync_delete_tests.h"
#include <renderer/gxm_types.h>
#include <gxm/state.h>
#include <display/state.h>
#include <emscripten.h>
#include <dlmalloc.h>

extern "C" struct mallinfo mallinfo(void);
struct SceGxmShaderPatcher;
DECL_EXPORT(int, sceGxmInitialize, const SceGxmInitializeParams *);
DECL_EXPORT(int, sceGxmTerminate);
DECL_EXPORT(int, sceGxmShaderPatcherCreate, const SceGxmShaderPatcherParams *, Ptr<SceGxmShaderPatcher> *);
DECL_EXPORT(int, sceGxmShaderPatcherDestroy, Ptr<SceGxmShaderPatcher>);
DECL_EXPORT(int, sceGxmShaderPatcherCreateVertexProgram, SceGxmShaderPatcher *, const SceGxmRegisteredProgram *,
    const SceGxmVertexAttribute *, uint32_t, const SceGxmVertexStream *, uint32_t, Ptr<SceGxmVertexProgram> *);
DECL_EXPORT(int, sceGxmShaderPatcherCreateFragmentProgram, SceGxmShaderPatcher *, const SceGxmRegisteredProgram *,
    SceGxmOutputRegisterFormat, SceGxmMultisampleMode, const SceGxmBlendInfo *, Ptr<const SceGxmProgram>, Ptr<SceGxmFragmentProgram> *);
DECL_EXPORT(int, sceGxmShaderPatcherReleaseVertexProgram, SceGxmShaderPatcher *, Ptr<SceGxmVertexProgram>);
DECL_EXPORT(int, sceGxmShaderPatcherReleaseFragmentProgram, SceGxmShaderPatcher *, Ptr<SceGxmFragmentProgram>);
DECL_EXPORT(int, sceGxmShaderPatcherForceUnregisterProgram, SceGxmShaderPatcher *, SceGxmShaderPatcherId);

inline void test_gxm_vertex_slots() {
    {
        struct Input {
            SceGxmProgram gxp;
            SceGxmProgramParameter parameter;
        } input{};
        input.gxp.parameters_offset = offsetof(Input, parameter) - offsetof(SceGxmProgram, parameters_offset);
        input.gxp.parameter_count = 1;
        input.parameter.category = SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE;
        input.parameter.semantic = SCE_GXM_PARAMETER_SEMANTIC_INDEX;
        input.parameter.array_size = 1;
        SceGxmVertexProgram vp{};
        browser::WebGPUVertexProgramData builtin{};
        builtin.attribute_infos[0].location = 0;
        REQUIRE(builtin.prepare(vp, input.gxp) && builtin.uses_vertex_id && !builtin.slot_count);

        input.parameter.semantic = SCE_GXM_PARAMETER_SEMANTIC_NONE;
        input.parameter.array_size = 2;
        vp.streams.resize(1);
        vp.attributes = {{0, 0, SCE_GXM_ATTRIBUTE_FORMAT_F32, 4, 0}};
        browser::WebGPUVertexProgramData array{};
        array.attribute_infos[0] = shader::usse::AttributeInformation(0, SCE_GXM_PARAMETER_TYPE_F32, 4, false, false, false);
        REQUIRE(!array.prepare(vp, input.gxp));
    }

    struct RawInput {
        SceGxmParameterType type;
        uint8_t lanes, words;
        SceGxmAttributeFormat format;
    };
    for (const auto raw : {
             RawInput{SCE_GXM_PARAMETER_TYPE_F16, 2, 1, SCE_GXM_ATTRIBUTE_FORMAT_U16},
             RawInput{SCE_GXM_PARAMETER_TYPE_F16, 4, 2, SCE_GXM_ATTRIBUTE_FORMAT_U16},
             RawInput{SCE_GXM_PARAMETER_TYPE_U8, 4, 1, SCE_GXM_ATTRIBUTE_FORMAT_U8},
             RawInput{SCE_GXM_PARAMETER_TYPE_S8, 4, 1, SCE_GXM_ATTRIBUTE_FORMAT_U8},
             RawInput{SCE_GXM_PARAMETER_TYPE_C10, 3, 1, SCE_GXM_ATTRIBUTE_FORMAT_U8}}) {
        SceGxmVertexProgram vp{};
        vp.streams.resize(1);
        vp.streams[0].stride = raw.words * 4;
        vp.attributes = {{0, 0, SCE_GXM_ATTRIBUTE_FORMAT_UNTYPED, raw.words, 0}};
        browser::WebGPUVertexProgramData program{};
        program.attribute_infos[0] = shader::usse::AttributeInformation(0, raw.type, raw.lanes, false, false, true);
        REQUIRE(program.prepare(vp, {}));
        const auto &a = program.attributes[0];
        const unsigned lanes = raw.type == SCE_GXM_PARAMETER_TYPE_C10 ? 4 : raw.lanes;
        REQUIRE(!a.needs_conversion && a.output_format == raw.format);
        REQUIRE(a.components == lanes && program.vertex_extent[0] == raw.words * 4);

        ++vp.streams[0].stride;
        browser::WebGPUVertexProgramData packed{};
        packed.attribute_infos = program.attribute_infos;
        SceGxmProgram gxp{};
        gxp.program_flags = SCE_GXM_PROGRAM_FLAG_INDEX_USED;
        REQUIRE(packed.prepare(vp, gxp) && packed.uses_vertex_id && !program.uses_vertex_id);
        const auto &b = packed.attributes[0];
        REQUIRE(b.needs_conversion && b.output_format == packed.uint32_format && b.components == lanes);
        const uint8_t bytes[] = {255, 128, 1, 0, 0, 128, 255, 127};
        uint32_t values[4]{};
        b.convert(reinterpret_cast<uint8_t *>(values), bytes, vp.streams[0].stride, b.converted_stride);
        for (unsigned i = 0; i < lanes; ++i)
            REQUIRE(values[i] == (raw.format == SCE_GXM_ATTRIBUTE_FORMAT_U8 ? bytes[i] : bytes[2*i] + 256u * bytes[2*i+1]));
    }
    {
        SceGxmVertexProgram vp{};
        vp.streams.resize(1);
        vp.attributes = {{0, 0, SCE_GXM_ATTRIBUTE_FORMAT_UNTYPED, 2, 0}};
        browser::WebGPUVertexProgramData program{};
        program.attribute_infos[0] = shader::usse::AttributeInformation(0, SCE_GXM_PARAMETER_TYPE_C10, 4, false, false, true);
        REQUIRE(!program.prepare(vp, {})); // five raw bytes require multiple shader locations
    }

    {
        SceGxmVertexProgram vp{};
        vp.streams.resize(1);
        vp.streams[0].stride = 8;
        vp.attributes = {{0, 0, SCE_GXM_ATTRIBUTE_FORMAT_U8, 4, 0}, {0, 4, SCE_GXM_ATTRIBUTE_FORMAT_S16, 2, 1}};
        browser::WebGPUVertexProgramData program{};
        program.attribute_infos[0].gxm_type = SCE_GXM_PARAMETER_TYPE_U8;
        program.attribute_infos[1].gxm_type = SCE_GXM_PARAMETER_TYPE_S16;
        program.attribute_infos[1].location = 1;
        REQUIRE(program.prepare(vp, {}));
        REQUIRE(program.direct_streams == 1);
        REQUIRE(program.slot_count == 1);
        REQUIRE(program.attributes[0].output_format == SCE_GXM_ATTRIBUTE_FORMAT_U8);
        REQUIRE(program.attributes[1].output_format == SCE_GXM_ATTRIBUTE_FORMAT_S16);

        vp.streams[0].stride = 9;
        vp.attributes[0].componentCount = 3;
        vp.attributes[1].offset = 5;
        browser::WebGPUVertexProgramData packed{};
        packed.attribute_infos = program.attribute_infos;
        REQUIRE(packed.prepare(vp, {}));
        REQUIRE(packed.direct_streams == 0 && packed.slot_count == 2);
        const auto &u = packed.attributes[0], &i = packed.attributes[1];
        REQUIRE(u.output_format == program.uint32_format && i.output_format == program.sint32_format);
        const uint8_t bytes[] = {255, 128, 1, 0, 0, 0, 128, 255, 127, 2, 3, 4, 0, 0, 255, 255, 0, 0};
        uint32_t values[6];
        int32_t signed_values[4];
        u.convert(reinterpret_cast<uint8_t *>(values), bytes, 9, sizeof(values));
        i.convert(reinterpret_cast<uint8_t *>(signed_values), bytes + i.offset, 9, sizeof(signed_values));
        REQUIRE(values[0] == 255 && values[1] == 128 && values[2] == 1 && values[3] == 2 && values[5] == 4);
        REQUIRE(signed_values[0] == -32768 && signed_values[1] == 32767 && signed_values[2] == -1 && signed_values[3] == 0);

        for (auto format : {SCE_GXM_ATTRIBUTE_FORMAT_S8, SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32}) {
            browser::WebGPUVertexProgramData invalid{};
            invalid.attribute_infos = program.attribute_infos;
            vp.attributes[0].format = format;
            REQUIRE(!invalid.prepare(vp, {}));
        }
    }

    for (auto type : {SCE_GXM_PARAMETER_TYPE_U32, SCE_GXM_PARAMETER_TYPE_S32}) {
        SceGxmVertexProgram vp{};
        vp.streams.resize(1);
        vp.attributes = {{0, 0, SCE_GXM_ATTRIBUTE_FORMAT_UNTYPED, 1, 0},
            {0, 2048, SCE_GXM_ATTRIBUTE_FORMAT_UNTYPED, 4, 1}};
        browser::WebGPUVertexProgramData program{};
        program.attribute_infos[0].gxm_type = program.attribute_infos[1].gxm_type = type;
        program.attribute_infos[1].location = 1;
        REQUIRE(program.prepare(vp, {}));
        const auto &constant = program.attributes[1];
        REQUIRE(!program.attributes[0].needs_conversion && constant.needs_conversion);
        REQUIRE(constant.output_format == (type == SCE_GXM_PARAMETER_TYPE_U32 ? program.uint32_format : program.sint32_format));
        REQUIRE(program.attributes[0].output_format == constant.output_format);
        REQUIRE(constant.converted_stride == 0);
        for (uint32_t highest : {65535u, 0x10000000u})
            REQUIRE(constant.converted_size(highest) == 16);
        const uint32_t input[] = {0xffffffff, 0x80000001, 0x7fffffff, 0x12345678};
        uint32_t output[4];
        constant.convert(reinterpret_cast<uint8_t *>(output), reinterpret_cast<const uint8_t *>(input), 0, sizeof(output));
        REQUIRE(std::equal(std::begin(input), std::end(input), output));
    }

    // All attributes convert from a single packed stream. The source itself
    // must not take a slot, even at the WebGPU baseline limit.
    for (unsigned count : {8u, 9u}) {
        SceGxmVertexProgram vp{};
        vp.streams.resize(1);
        vp.streams[0].stride = 10;
        browser::WebGPUVertexProgramData program{};
        for (uint16_t i = 0; i < count; ++i) {
            vp.attributes.push_back({0, i, SCE_GXM_ATTRIBUTE_FORMAT_U8, 1, i});
            program.attribute_infos[i].location = i;
        }
        REQUIRE(program.prepare(vp, {}));
        REQUIRE(program.direct_streams == 0);
        REQUIRE(program.slot_count == count);
        REQUIRE((program.slot_count > program.max_vertex_buffers) == (count == 9));
        for (unsigned i = 0; i < count; ++i) {
            REQUIRE(program.attributes[i].needs_conversion);
            REQUIRE(program.attributes[i].slot == i);
        }
    }

    // The limit applies to the attribute end even on constant (stride 0) streams.
    for (const uint16_t stride : {0, 2048, 2052}) {
        SceGxmVertexProgram vp{};
        vp.streams.resize(1);
        vp.streams[0].stride = stride;
        vp.attributes = {{0, 2044, SCE_GXM_ATTRIBUTE_FORMAT_F32, 1, 0}, {0, 2048, SCE_GXM_ATTRIBUTE_FORMAT_F32, 1, 1}};
        browser::WebGPUVertexProgramData program{};
        program.attribute_infos[0].location = 0;
        program.attribute_infos[1].location = 1;
        REQUIRE(program.prepare(vp, {}));
        REQUIRE(program.attributes[0].needs_conversion == (stride > 2048));
        REQUIRE(program.attributes[1].needs_conversion);
        REQUIRE(program.direct_streams == (stride > 2048 ? 0u : 1u));
    }

    SceGxmVertexProgram vp{};
    vp.streams.resize(9);
    vp.streams[8].stride = 16;
    vp.attributes = {{8, 0, SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, 0}, {8, 8, SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, 1}};
    browser::WebGPUVertexProgramData program{};
    program.attribute_infos[0].location = 0;
    program.attribute_infos[1].location = 1;
    REQUIRE(program.prepare(vp, {}));
    REQUIRE(program.slot_count == 1);
    REQUIRE(program.direct_streams == (1u << 8));
    REQUIRE(program.attributes[0].slot == 0 && program.attributes[1].slot == 0);
}

// Actual patcher callbacks on an ARM thread reuse the same guest slots. Host
// allocations must return to the warmed baseline after each pair of releases.
inline void test_gxm_patcher(EmuEnvState &env, SceUID tid, Address data) {
    auto *slot = Ptr<uint32_t>(data).get(env.mem);
    const uint32_t callbacks[] = {
        0xe5900000, 0xe12fff1e, // alloc: ldr r0, [r0]; bx lr
        0xe5902004, 0xe2822001, 0xe5802004, 0xe12fff1e // free: ++userData[1]; bx lr
    };
    std::memcpy(slot + 4, callbacks, sizeof(callbacks));
    SceGxmShaderPatcherParams params{};
    params.userData = Ptr<void>(data);
    params.hostAllocCallback = Ptr<SceGxmShaderPatcherHostAllocCallback>(data + 16);
    params.hostFreeCallback = Ptr<SceGxmShaderPatcherHostFreeCallback>(data + 24);
    slot[0] = data + 256;
    Ptr<SceGxmShaderPatcher> handle;
    REQUIRE(export_sceGxmShaderPatcherCreate(env, tid, "fixture", &params, &handle) == 0);
    auto *patcher = handle.get(env.mem);
    const auto make_program = [&](Address base, uint32_t flags) {
        auto *gxp = Ptr<SceGxmProgram>(base).get(env.mem);
        *gxp = {};
        gxp->size = sizeof(*gxp) + sizeof(SceGxmProgramVertexVaryings);
        gxp->varyings_offset = sizeof(*gxp) - offsetof(SceGxmProgram, varyings_offset);
        gxp->program_flags = flags;
        gxp->primary_reg_count = 1;
        return Ptr<const SceGxmProgram>(base);
    };
    const auto vertex = make_program(data + 1024, 0);
    const auto fragment = make_program(data + 1536, SCE_GXM_PROGRAM_FLAG_FRAGMENT);
    const SceGxmShaderPatcherId vid(data + 2048), fid(data + 2064);
    SceGxmVertexAttribute attr{0, 0, SCE_GXM_ATTRIBUTE_FORMAT_F32, 4, 0};
    SceGxmVertexStream stream{};
    stream.stride = 16;
    // Different callback sequences can leave different allocator padding.
    size_t baseline[2]{};
    constexpr unsigned warm_cycles = 68;
    constexpr unsigned after_terminate = warm_cycles + 1;
    for (unsigned i = 0; i <= after_terminate; ++i) {
        vid.get(env.mem)->program = vertex;
        fid.get(env.mem)->program = fragment;
        slot[1] = 0;
        Ptr<SceGxmVertexProgram> vp;
        Ptr<SceGxmFragmentProgram> fp;
        const auto create_vertex = [&] {
            return export_sceGxmShaderPatcherCreateVertexProgram(env, tid, "fixture", patcher,
                vid.get(env.mem), &attr, 1, &stream, 1, &vp);
        };
        slot[0] = data + 2560;
        attr.componentCount = 0;
        REQUIRE(create_vertex() == SCE_GXM_ERROR_DRIVER && !vp && slot[1] == 1);
        attr.componentCount = 4;
        REQUIRE(create_vertex() == 0 && vp.get(env.mem)->renderer_data);
        REQUIRE(create_vertex() == 0 && vp.get(env.mem)->reference_count == 2);
        REQUIRE(export_sceGxmShaderPatcherReleaseVertexProgram(env, tid, "fixture", patcher, vp) == 0);
        REQUIRE(slot[1] == 1 && vp.get(env.mem)->renderer_data);
        slot[0] = data + 3072;
        REQUIRE(export_sceGxmShaderPatcherCreateFragmentProgram(env, tid, "fixture", patcher, fid.get(env.mem),
            SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4, SCE_GXM_MULTISAMPLE_NONE, nullptr, vertex, &fp) == 0);
        REQUIRE(fp.get(env.mem)->renderer_data);
        if (i >= warm_cycles) {
            // Guest callbacks can change allocator padding. Isolate the last
            // two releases so their measured cost excludes those callbacks.
            auto *v = static_cast<browser::WebGPUVertexProgram &>(*vp.get(env.mem)->renderer_data).data;
            auto *f = static_cast<browser::WebGPUFragmentProgram &>(*fp.get(env.mem)->renderer_data).data;
            v->retain();
            f->retain();
            if (i == after_terminate)
                REQUIRE(export_sceGxmTerminate(env, tid, "fixture") == 0 && !env.renderer);
            REQUIRE(export_sceGxmShaderPatcherReleaseVertexProgram(env, tid, "fixture", patcher, vp) == 0);
            REQUIRE(export_sceGxmShaderPatcherForceUnregisterProgram(env, tid, "fixture", patcher, fid) == 0);
            REQUIRE(slot[1] == 4);
            REQUIRE(v->refs == 1 && f->refs == 1);
            const size_t payload = sizeof(*v) + v->gxp_bytes.capacity() + sizeof(*f) + f->gxp_bytes.capacity();
            const auto retained = mallinfo().uordblks;
            v->release();
            f->release();
            REQUIRE(mallinfo().uordblks + payload <= retained);
            continue;
        }
        if (i % 2) {
            REQUIRE(export_sceGxmShaderPatcherForceUnregisterProgram(env, tid, "fixture", patcher, vid) == 0);
            REQUIRE(export_sceGxmShaderPatcherForceUnregisterProgram(env, tid, "fixture", patcher, fid) == 0);
            REQUIRE(slot[1] == 5);
        } else {
            REQUIRE(export_sceGxmShaderPatcherReleaseVertexProgram(env, tid, "fixture", patcher, vp) == 0);
            REQUIRE(export_sceGxmShaderPatcherReleaseFragmentProgram(env, tid, "fixture", patcher, fp) == 0);
            REQUIRE(slot[1] == 3);
        }
        if (i < 4)
            baseline[i % 2] = mallinfo().uordblks;
        else
            REQUIRE(mallinfo().uordblks == baseline[i % 2]);
    }
    std::puts("GXM post-terminate release and unregister: all program allocations freed");
    REQUIRE(export_sceGxmShaderPatcherDestroy(env, tid, "fixture", handle) == 0);
    std::puts("GXM patcher: 64 cycles with stable live allocation bytes");
}

inline void test_gxm_lifetime(EmuEnvState &env, vita3k::web::GuestThreadRuntime &runtime) {
    const Address code = alloc(env.mem, 4096, "GXM fixture code");
    const Address data = alloc(env.mem, 4096, "GXM fixture data");
    REQUIRE(code && data);
    std::memset(Ptr<void>(data).get(env.mem), 0, 4096);
    SceGxmInitializeParams params{};
    constexpr uint32_t notification_wait = 0x9F448E79, add_entry = 0xEC5C26B5;
    const Address notification = data + 128, result = data + 144;
    env.kernel.call_import = [&](CPUState &cpu, uint32_t nid, SceUID tid) {
        REQUIRE(nid == notification_wait || nid == add_entry);
        if (nid == notification_wait && tid != env.gxm.display_queue_thread) {
            test_gxm_patcher(env, tid, data);
            params.displayQueueCallback = Ptr<void>(code);
            params.displayQueueCallbackDataSize = sizeof(SceGxmNotification);
            params.displayQueueMaxPendingCount = 1;
            REQUIRE(export_sceGxmInitialize(env, tid, "fixture", &params) == 0);
            *Ptr<SceGxmNotification>(notification).get(env.mem) = {env.gxm.notification_region, 1};
        }
        REQUIRE(call_import(env, cpu, nid, tid));
    };
    REQUIRE(runtime.attach(env));
    EM_ASM({ Module['vita3kNullGpu'] = true; });
    REQUIRE(export_sceGxmInitialize(env, 0, "fixture", &params) == 0);
    REQUIRE(env.gxm.initialized && env.renderer && env.gxm.display_queue_thread && env.gxm.notification_region);
    guest_sync_delete::build_call(env.mem, code, notification_wait, {notification, 0, 0, 0, 0}, result);
    auto waiter = env.kernel.create_thread(env.mem, "GXM waiter", Ptr<const void>(code), SCE_KERNEL_DEFAULT_PRIORITY_USER,
        SCE_KERNEL_THREAD_CPU_AFFINITY_MASK_DEFAULT, SCE_KERNEL_STACK_SIZE_USER_MAIN, nullptr);
    REQUIRE(waiter && waiter->start(0, Ptr<void>{}, false) == 0);
    REQUIRE(runtime.resume(4096).failed == 0 && waiter->status == ThreadStatus::wait);
    // Park the inline display callback on the same notification. Its producer
    // will return from AddEntry only after termination has reclaimed the pool.
    const Address gate = data + 1024, submit = code + 512;
    auto *sync = new (Ptr<SceGxmSyncObject>(gate).get(env.mem)) SceGxmSyncObject{};
    guest_sync_delete::build_call(env.mem, submit, add_entry, {gate, gate, notification, 0, 0}, result + 4);
    auto producer = env.kernel.create_thread(env.mem, "GXM producer", Ptr<const void>(submit), SCE_KERNEL_DEFAULT_PRIORITY_USER,
        SCE_KERNEL_THREAD_CPU_AFFINITY_MASK_DEFAULT, SCE_KERNEL_STACK_SIZE_USER_MAIN, nullptr);
    REQUIRE(producer && producer->start(0, Ptr<void>{}, false) == 0);
    REQUIRE(runtime.resume(4096).failed == 0 && env.gxm.display_queue.size() == 1);
    REQUIRE(env.kernel.get_thread(env.gxm.display_queue_thread)->status == ThreadStatus::wait);
    EM_ASM({
        Module['vita3kGxm'] = { terminate: async () => { throw new Error('fixture rejected termination'); } };
    });
    REQUIRE(export_sceGxmTerminate(env, 0, "fixture") == SCE_GXM_ERROR_DRIVER);
    REQUIRE(!env.gxm.initialized && !env.renderer && !env.gxm.display_queue_thread && !env.gxm.notification_region);
    REQUIRE(env.display.abort && export_sceGxmTerminate(env, 0, "fixture") == SCE_GXM_ERROR_UNINITIALIZED);
    const auto deadline = runtime.now_us() + 2000000;
    while (waiter->status != ThreadStatus::dormant || producer->status != ThreadStatus::dormant) {
        REQUIRE(runtime.now_us() < deadline);
        REQUIRE(runtime.resume(64).failed == 0);
    }
    REQUIRE(!env.gxm.display_queue.size() && !env.gxm.display_callback_pool && !sync->timestamp_current);
    sync->~SceGxmSyncObject();
    REQUIRE(runtime.shutdown());
    std::puts("GXM failed termination: waiter released and session torn down");
}
