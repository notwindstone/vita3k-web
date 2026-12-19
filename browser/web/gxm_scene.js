// SPDX-License-Identifier: GPL-2.0-or-later
// GXM scene consumer (GXS2 stream, produced by browser/src/gxm_webgpu_bridge.cpp).
//
// Render targets stay on the GPU for their whole life, keyed by the guest color
// surface (address, format, size). Scene encoding stays synchronous after
// pipeline preflight. Guest memory
// receives rendered pixels only through opt-in surface sync (readTarget).
// Textures over a render target's texels sample it (or a copy of the
// rectangle they cover); others arrive as RGBA8 mip chains the producer
// decoded and caches by content. Transfers into a target arrive as texel
// writes (WRITE_TEXELS). Presentation
// draws the displayed target into an OffscreenCanvas when the page attached
// one, and posts sampled frames for headless observers.
//
// The asynchronous calls suspend guest execution: init() at
// sceGxmInitialize, registerProgram() when a draw first uses a shader program,
// prepareScenePipelines() on a miss, waitForCapacity() on a full GPU queue,
// and readTarget() when surface sync is on.
import { createGXPShaderAdapter } from './gxp_shader_adapter.js';
import { GpuQueue } from './gpu_queue.js';

let device, compiler, unclippedDepth = false;
let transientDepthSupported = false, componentSwizzle = false, sharedUploads = false;
const traceShaders = (() => { try { return new URL(self.location.href).searchParams.has('gxmTrace'); } catch { return false; } })();
const programs = new Map();  // id -> { wgsl, fragment, module }
const targets = new Map();   // guest color address -> target
let downscaledTargets = 0;
const textures = new Map();  // producer texture id -> { texture, view }
const pipelines = new Map(); // pipeline words hash -> [{ words, pipeline }]
const samplers = new Map();
const ring = Array.from({ length: 3 }, () => ({ size: 0, groups: new Map(), lastKey: -1, lastGroup: null }));
let slotIndex = 0, batchEncoder = null, batchOffset = 0, idleTimer;
let batchId = 1, batchScenes = 0, nextGen = 1;
let lastSceneAt = 0;
const idleMs = 24, alignment = 256, maxBatchScenes = 32;
const groupLimit = 1024;
const textureLayouts = new Map(), pipelineLayouts = new Map();
const textureGroups = new Map(); // LRU by hash, verified by words including resource generations
const streamOffsets = new Uint32Array(16), streamSizes = new Uint32Array(16);
const dynamicOffsets = new Uint32Array(4);
const depthScratch = new Map(); // dimensions, format and usage -> reusable depth attachment
const depthSurfaces = new Map(); // `${depth}:${stencil}` guest addresses -> kept depth/stencil texture
let layouts;
let canvas, canvasContext, canvasFormat, blitSampler;
const blitPipelines = new Map();
let presentGeneration = 0;
// Device generation: 'active' until device.lost resolves. After loss every
// WebGPU call on this device fails, so the scene layer stops submitting and
// presenting (counted, not silent) and the page is told to offer a restart.
// Emulation/audio never touch WebGPU, which is why a lost device looks like
// a frozen frame with a live game behind it.
let deviceState = 'active';
let deviceInfo = {};
let deviceLostInfo = null;
let notifyDeviceLost = null;
let gpuQueue;
// Bound ALL submissions, including presentation/readback. A full queue makes
// the C++ producer suspend and retry, preserving persistent targets, texture
// uploads and inter-scene dependencies. Arbitrary scene drops corrupt them.
const maxInFlight = (() => {
  try {
    const raw = new URL(self.location.href).searchParams.get('maxInFlight');
    if (raw === null) return 6;
    const value = Number(raw);
    return Number.isSafeInteger(value) && value >= 0 && raw.trim() !== '' ? value : 6;
  } catch {
    return 6; // 0 disables the valve
  }
})();
let throttleReportedAt = -Infinity;
const stagingBuffers = [], transientTextures = []; // uploads and resources still referenced by this encoder
const stats = { scenes: 0, draws: 0, pipelines: 0, textureUploads: 0, presents: 0, bindGroups: 0, submitMs: 0, uploadMs: 0, sceneBytes: 0, surfaceSyncs: 0, droppedScenes: 0, presentFailures: 0, stateSkips: 0, throttledScenes: 0, throttledPresents: 0, colorSnapshots: 0, drawParts: 0 };
// Redundant state-change filter (reset per pass): every WebGPU call from a
// worker crosses into the browser/GPU process, so re-emitting unchanged
// bindings, buffers, viewport, scissor or stencil reference each draw costs
// real IPC time on a phone CPU. Skipping identical state is a no-op visually.
const lastGroups = [null, null, null, null];
const lastDyn = [-1, -1, -1, -1];
const lastVB = new Int32Array(16), lastVBSize = new Int32Array(16);
const lastViewport = new Float32Array(4), lastScissor = new Int32Array(4);
let lastPipeline = null, lastIndexSize = 0, lastStencil = -1;
function resetPassState() {
  lastPipeline = null;
  lastGroups[0] = lastGroups[1] = lastGroups[2] = lastGroups[3] = null;
  lastDyn[0] = lastDyn[1] = lastDyn[2] = lastDyn[3] = -1;
  lastVB.fill(-1); lastVBSize.fill(-1);
  lastViewport.fill(-1); lastScissor.fill(-1);
  lastIndexSize = 0; lastStencil = -1;
}
let log = message => console.warn(message);
let statsReportedAt = 0;
const warned = new Set();
const warnOnce = message => {
  if (warned.has(message)) return;
  warned.add(message);
  log(`[gxm-scene] ${message}`);
};

async function probeUsage(name, probe) {
  device.pushErrorScope('validation');
  let failure;
  try { probe(); } catch (error) { failure = error; }
  const validation = await device.popErrorScope();
  if (!failure && !validation) return true;
  log(`[gxm-scene] ${name} unavailable: ${(failure ?? validation).message}`);
  return false;
}

function probeSharedUploads() {
  const data = new Uint8Array(new SharedArrayBuffer(4));
  const buffer = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST });
  let texture;
  try {
    texture = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, data);
    device.queue.writeTexture({ texture }, data, { bytesPerRow: 4 }, [1, 1]);
  } finally {
    buffer.destroy();
    texture?.destroy();
  }
}

export async function init({ compilerURL, nagaURL, wasiShimURL, logger, onDeviceLost, submissionProtocol, titleId }) {
  if (logger) log = logger;
  // A stale runtime supplies one payload and different timing pointers.
  if (submissionProtocol !== 2)
    throw new Error('Renderer/runtime mismatch: rebuild vita3k_web_dist for GXS2');
  if (device) {
    // sceGxmInitialize after termination starts a new guest address space
    // for cached GPU objects, even when the device and compiler survive.
    if (gpuQueue.failure) throw gpuQueue.failure;
    await terminate();
    return startSession(titleId);
  }
  if (!globalThis.navigator?.gpu)
    throw new Error(globalThis.isSecureContext
      ? 'WebGPU unavailable: navigator.gpu is missing in this browser context'
      : 'WebGPU unavailable: this origin is not a secure context (use https:// or http://localhost)');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const info = adapter.info ?? {};
  deviceInfo = { vendor: info.vendor ?? '', architecture: info.architecture ?? '',
    device: info.device ?? '', description: info.description ?? '' };
  log(`[gxm-scene] adapter: ${info.vendor} ${info.architecture} ${info.device} ${info.description}`);
  // GXM has no depth clipping to [0, w]: Persona 4 Golden's 2D draws sit at
  // z = w after the viewport transform, which rounding pushes just outside
  // WebGPU's clip volume. With depth-clip-control the depth is clamped to
  // the viewport range instead of culling the primitive.
  unclippedDepth = adapter.features.has('depth-clip-control');
  componentSwizzle = adapter.features.has('texture-component-swizzle');
  const requiredFeatures = [];
  if (unclippedDepth) requiredFeatures.push('depth-clip-control');
  if (componentSwizzle) requiredFeatures.push('texture-component-swizzle');
  const extraSnapshot = adapter.limits.maxSampledTexturesPerShaderStage >= 17;
  device = await adapter.requestDevice({
    requiredFeatures,
    ...(extraSnapshot ? { requiredLimits: { maxSampledTexturesPerShaderStage: 17 } } : {}),
  });
  if (!unclippedDepth) log('[gxm-scene] depth-clip-control unavailable: primitives on the far plane may be clipped');
  // The bridge may pass this explicitly; otherwise fall back to the worker's
  // global hook (same pattern as vita3kGxmReady/vita3kWebOnGpuFrame).
  notifyDeviceLost = onDeviceLost ?? ((detail) => globalThis.vita3kWebOnGxmDevice?.(detail));
  gpuQueue = new GpuQueue(device.queue, { maxInFlight, onFailure: error => {
    releaseBatch();
    for (const { buffer, copy, reject } of activeReadbacks) {
      reject(error);
      buffer.destroy();
      copy?.destroy();
    }
    activeReadbacks.clear();
    releaseSession();
    for (const slot of ring) {
      slot.buffer?.destroy();
      clearBufferGroups(slot);
    }
    if (deviceState !== 'active') return;
    deviceState = 'error';
    deviceLostInfo = { reason: 'queue-error', message: error.message };
    log(`[gxm-device] queue error: ${error.message}`);
    try { notifyDeviceLost?.({ ...deviceLostInfo, adapter: deviceInfo }); } catch {}
  } });
  log(`[gxm-scene] lossless back-pressure: maxInFlight=${maxInFlight} submissions`);
  device.lost.then((lost) => {
    deviceState = 'lost';
    deviceLostInfo = { reason: lost?.reason ?? 'unknown', message: lost?.message ?? '' };
    gpuQueue.fail(new Error(`WebGPU device lost: ${deviceLostInfo.reason} ${deviceLostInfo.message}`));
    log(`[gxm-device] lost reason=${deviceLostInfo.reason} message=${deviceLostInfo.message}`);
    try { notifyDeviceLost?.({ ...deviceLostInfo, adapter: deviceInfo }); } catch {}
  });
  device.addEventListener('uncapturederror', event => gpuQueue.fail(event.error));
  [compiler, transientDepthSupported, sharedUploads] = await Promise.all([
    createGXPShaderAdapter({ compilerURL, nagaURL, wasiShimURL }),
    !!GPUTextureUsage.TRANSIENT_ATTACHMENT && probeUsage('transient depth', () => {
      device.createTexture({ size: [1, 1], format: 'depth24plus-stencil8',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TRANSIENT_ATTACHMENT }).destroy();
    }),
    typeof SharedArrayBuffer !== 'undefined' && probeUsage('shared uploads', probeSharedUploads),
  ]);
  const bufferEntry = (binding, visibility, type) =>
    ({ binding, visibility, buffer: { type, hasDynamicOffset: true } });
  const empty = device.createBindGroupLayout({ entries: [] });
  layouts = {
    buffers: device.createBindGroupLayout({ entries: [
      bufferEntry(0, GPUShaderStage.VERTEX, 'uniform'),
      bufferEntry(1, GPUShaderStage.FRAGMENT, 'uniform'),
      bufferEntry(2, GPUShaderStage.VERTEX, 'read-only-storage'),
      bufferEntry(3, GPUShaderStage.FRAGMENT, 'read-only-storage'),
    ] }),
    empty,
  };
  // Group 1: the snapshot of the target a fragment program reads its current
  // color from (the browser compiler's sampled_fragcolor feature).
  layouts.fragColor = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } }] });
  layouts.dummyView = device.createTexture({ size: [1, 1], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING }).createView();
  layouts.emptyGroup = device.createBindGroup({ layout: empty, entries: [] });
  await prepareBlit('rgba8unorm');
  startSession(titleId);
}

function textureLayout(stage, mask) {
  if (!mask) return layouts.empty;
  const key = stage * 65536 + mask;
  let layout = textureLayouts.get(key);
  if (!layout) {
    const visibility = stage ? GPUShaderStage.VERTEX : GPUShaderStage.FRAGMENT;
    const entries = [];
    for (let bits = mask; bits; bits &= bits - 1) {
      const binding = (31 - Math.clz32(bits & -bits)) * 2;
      entries.push({ binding, visibility, texture: { sampleType: 'float' } },
        { binding: binding + 1, visibility, sampler: { type: 'filtering' } });
    }
    layout = device.createBindGroupLayout({ entries });
    textureLayouts.set(key, layout);
  }
  return layout;
}

function pipelineLayout(vertex, fragment) {
  const key = (fragment.readsColor ? 2 ** 32 : 0) + vertex.texMask * 65536 + fragment.texMask;
  let layout = pipelineLayouts.get(key);
  if (!layout) {
    layout = device.createPipelineLayout({ bindGroupLayouts: [
      layouts.buffers, fragment.readsColor ? layouts.fragColor : layouts.empty,
      textureLayout(1, vertex.texMask), textureLayout(0, fragment.texMask),
    ] });
    pipelineLayouts.set(key, layout);
  }
  return layout;
}

// Translation of one GXP (vertex or fragment) into WGSL. `id` is the
// producer's program id; the same GXP bytes always get the same id.
const textureFormats = new Uint32Array(32).fill(0x0c000000); // RGBA8 after producer decode
const prewarmedPrograms = new Map(), prewarmedPipelines = new Map();
let titleId, sessionGen = 0, saveTimer = 0;
let unsaved = new Map();
const pendingScenes = new Set();

function saveRecipes() {
  clearTimeout(saveTimer);
  saveTimer = 0;
  if (!unsaved.size) return;
  const recipes = unsaved;
  unsaved = new Map();
  return compiler.savePipelineRecipes(titleId, recipes);
}

function checkSession(gen) {
  if (gen !== sessionGen) throw gpuQueue.failure ?? new Error('GXM session ended');
}

function programFor(hash, fragment, snapshot, gen, gxp, id = hash) {
  const key = hash && `${hash}:${+fragment}:${+snapshot}`;
  if (hash && prewarmedPrograms.has(key)) return prewarmedPrograms.get(key);
  const source = gxp === undefined ? compiler.readCachedShader(hash, textureFormats, snapshot)
    : compiler.translate(gxp, { textureFormats, requireSnapshot: snapshot, digestHex: hash });
  const result = Promise.resolve(source).then(shader => {
    checkSession(gen);
    if (shader) return compileProgram(id, hash, fragment, shader);
  }).then(program => {
    checkSession(gen);
    if (snapshot && program && !program.readsColor) throw new Error(`GXP ${id} missing snapshot variant`);
    if (hash && program) prewarmedPrograms.set(key, program);
    else prewarmedPrograms.delete(key);
    return program;
  }).catch(error => {
    if (gen === sessionGen) prewarmedPrograms.delete(key);
    throw error;
  });
  if (hash) prewarmedPrograms.set(key, result);
  return result;
}

async function loadProgram(hash, fragment, gen, gxp, id) {
  const load = async snapshot => {
    const program = await programFor(hash, fragment, snapshot, gen, gxp, id);
    checkSession(gen);
    // A speculative read may have found an evicted shader while registration waited.
    if (!program && gxp !== undefined) return programFor(hash, fragment, snapshot, gen, gxp, id);
    return program;
  };
  const program = await load(false);
  if (program?.loweredBlend && !program.snapshot) {
    const snapshot = await load(true);
    if (!snapshot) return;
    program.snapshot = snapshot;
  }
  return program;
}

export async function registerProgram(id, gxp, fragment) {
  if (programs.has(id)) return;
  if (deviceState !== 'active') throw new Error('WebGPU device lost; restart the run');
  const gen = sessionGen;
  let hash;
  if (titleId) {
    // The threaded producer owns a shared view. Hash and translate the same private bytes.
    gxp = new Uint8Array(gxp);
    hash = await compiler.shaderHash(gxp);
    checkSession(gen);
  }
  const program = await loadProgram(hash, fragment, gen, gxp, id);
  checkSession(gen);
  programs.set(id, program);
}

async function compileProgram(id, hash, fragment, { wgsl, blendState = 0 }) {
  // ?gxmTrace=N (gxm_webgpu_bridge.cpp): also print each translated program.
  if (traceShaders) log(`[gxm-trace] program ${id} ${fragment ? 'fragment' : 'vertex'} WGSL:\n${wgsl}`);
  // Translation failures are local to this program. Keep shader validation
  // out of the uncaptured-error path, which stops the entire queue.
  device.pushErrorScope('validation');
  let module;
  try { module = device.createShaderModule({ code: wgsl }); }
  catch (error) { await device.popErrorScope(); throw error; }
  const [validation, info] = await Promise.all([device.popErrorScope(), module.getCompilationInfo()]);
  if (validation) throw new Error(`GXP ${id} WGSL: ${validation.message}`);
  const errors = info.messages.filter(message => message.type === 'error');
  if (errors.length) throw new Error(`GXP ${id} WGSL: ${errors.map(m => m.message).join('\n')}`);
  // A program that reads the current color gets a snapshot of the target
  // before each of its draws (DRAW below).
  const readsColor = fragment && wgsl.includes('fragColorSnapshot');
  let texMask = 0;
  for (const [, group, binding] of wgsl.matchAll(/@group\((\d+)\)\s*@binding\((\d+)\)/g)) {
    if (+group !== (fragment ? 3 : 2)) continue;
    if (+binding >= 32) throw new Error('GXP texture unit outside 0..15');
    texMask |= 1 << (binding >> 1);
  }
  if (readsColor && texMask === 0xffff && device.limits.maxSampledTexturesPerShaderStage < 17)
    throw new Error('GXP requires 16 fragment textures plus a color snapshot');
  const loweredBlend = fragment && (blendState & 3) === 2 ? {
    writeMask: blendState >>> 2 & 15,
    unormOnly: !!(blendState & (1 << 28)),
    blend: {
      color: blendComponent(blendState >>> 6 & 7, blendState >>> 12 & 15, blendState >>> 16 & 15),
      alpha: blendComponent(blendState >>> 9 & 7, blendState >>> 20 & 15, blendState >>> 24 & 15),
    },
  } : null;
  if (readsColor && loweredBlend) throw new Error(`GXP ${id} combines a color snapshot with hardware blending`);
  return { module, hash, fragment, readsColor, texMask, loweredBlend };
}

function fragmentFor(format, program, colorFunc, alphaFunc) {
  // SOP quantizes both the snapshot and the result to eight bits. Even
  // rgb10a2unorm would retain different values between overlapping draws.
  if (program?.loweredBlend && (colorFunc || alphaFunc || (program.loweredBlend.unormOnly && format !== 'rgba8unorm')))
    return program.snapshot;
  return program;
}

export async function attachCanvas(offscreen) {
  const context = offscreen.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const gen = sessionGen;
  try {
    await prepareBlit(format);
    checkSession(gen);
    context.configure({ device, format, alphaMode: 'opaque' });
    canvas = offscreen;
    canvasContext = context;
    canvasFormat = format;
  } catch (error) {
    log(`[gxm-device] canvas configure failed: ${error?.message ?? error}`);
    throw error;
  }
}

// GXM color formats the consumer renders to (base format | swizzle). The
// shaders write components in memory order, so a target's texels have the
// guest surface's bytes (rgba8unorm, rgb10a2unorm and rgba16float match the
// U8x4, U2U10U10U10 and F16x4 surfaces bit for bit).
const colorFormats = new Map([
  [0x00000000, 'rgba8unorm'],  // U8U8U8U8_ABGR
  [0x10000000, 'rgba8unorm'],  // U8U8U8U8 variants (swizzle handled by the shader)
  [0x60800000, 'rgb10a2unorm'], // U2U10U10U10_ABGR
  [0x61800000, 'rgb10a2unorm'],
  [0x01000000, 'rgba16float'], // F16F16F16F16
]);
const texelBytes = { rgba8unorm: 4, rgb10a2unorm: 4, rgba16float: 8 };
function colorFormat(guest) {
  const format = colorFormats.get(guest >>> 0) ?? colorFormats.get((guest & 0xf1800000) >>> 0);
  if (!format) throw new Error(`unsupported GXM color format ${(guest >>> 0).toString(16)}`);
  return format;
}

// A target is `scale` times its guest surface size in each dimension (texel
// writes, region copies and read-back use surface coordinates) and
// `renderScale` times its render pixels (viewport, scissor): the two differ
// for a downscaled surface, which renders at twice its size and is
// box-filtered into guest memory. Both come from the producer (BEGIN_PASS).
// Its depth surfaces and snapshot share its GPU size.
function targetFor(encoder, address, format, width, height, scale, renderScale) {
  const previous = targets.get(address);
  const sameSurface = previous && previous.width === width && previous.height === height && previous.guestFormat === format;
  if (sameSurface && previous.scale === scale && previous.renderScale === renderScale)
    return previous;
  const gpuFormat = colorFormat(format);
  const gpuWidth = width * scale, gpuHeight = height * scale;
  const texture = device.createTexture({ size: [gpuWidth, gpuHeight], format: gpuFormat,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING
      | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
  const target = { gen: nextGen++, address, width, height, scale, renderScale, gpuWidth, gpuHeight, guestFormat: format, gpuFormat, texture,
    view: texture.createView(), resolvedDirty: true, fresh: true };
  if (previous) {
    transientTextures.push(previous.texture);
    retireAttachments(previous);
    if (previous.scale !== previous.renderScale) --downscaledTargets;
  }
  if (scale !== renderScale) ++downscaledTargets;
  targets.set(address, target);
  // Changing the render mode does not discard the guest's color or alpha.
  if (sameSurface && !previous.fresh) {
    if (previous.gpuWidth === gpuWidth && previous.gpuHeight === gpuHeight) {
      encoder.copyTextureToTexture({ texture: previous.texture }, { texture }, [gpuWidth, gpuHeight]);
    } else {
      const { pipeline } = rescalePipeline(gpuFormat, previous.scale, scale);
      drawRescale(encoder, pipeline, previous.view, target.view);
    }
    target.fresh = false;
  }
  return target;
}

const depthFormats = new Map([
  [0x02444000, 'depth16unorm'], [0x00044000, 'depth32float'],
  [0x01266000, 'depth24plus-stencil8'], [0x00000000, 'depth24plus-stencil8'],
]);
function depthFormatFor(format) {
  return depthFormats.get(format >>> 0) ?? 'depth24plus-stencil8';
}
// Scratch depth survives only the splits of one pass. Guest surfaces are
// kept by address so other color targets can load their contents later.
function depthAttachmentFor(target, mode, format, depthAddress, stencilAddress, passSplits) {
  const gpuFormat = depthFormatFor(format);
  if (mode === 1) {
    const usage = GPUTextureUsage.RENDER_ATTACHMENT
      | (transientDepthSupported && !passSplits ? GPUTextureUsage.TRANSIENT_ATTACHMENT : 0);
    const key = `${target.gpuWidth}x${target.gpuHeight}:${gpuFormat}:${usage}`;
    let scratch = depthScratch.get(key);
    if (!scratch) {
      const texture = device.createTexture({ size: [target.gpuWidth, target.gpuHeight], format: gpuFormat, usage });
      scratch = { texture, view: texture.createView(), format: gpuFormat };
      depthScratch.set(key, scratch);
    }
    return scratch;
  }
  const key = `${depthAddress >>> 0}:${stencilAddress >>> 0}`;
  let surface = depthSurfaces.get(key);
  if (!surface || surface.format !== gpuFormat || surface.width !== target.gpuWidth || surface.height !== target.gpuHeight) {
    if (surface) transientTextures.push(surface.texture);
    const texture = device.createTexture({ size: [target.gpuWidth, target.gpuHeight], format: gpuFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT });
    surface = { texture, view: texture.createView(), format: gpuFormat, width: target.gpuWidth, height: target.gpuHeight, fresh: true };
    depthSurfaces.set(key, surface);
  }
  return surface;
}

// --- GXM state translation --------------------------------------------------
const blendOps = ['add', 'add', 'subtract', 'reverse-subtract', 'min', 'max'];
const blendFactors = ['zero', 'one', 'src', 'one-minus-src', 'src-alpha', 'one-minus-src-alpha',
  'dst', 'one-minus-dst', 'dst-alpha', 'one-minus-dst-alpha', 'src-alpha-saturated', 'dst-alpha'];
const compareFuncs = ['never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always'];
const stencilOps = ['keep', 'zero', 'replace', 'increment-clamp', 'decrement-clamp', 'invert',
  'increment-wrap', 'decrement-wrap'];
// GXS2 uses typed guest formats plus 32-bit unsigned and signed integers.
const vertexFormats = {
  0: { 2: 'uint8x2', 4: 'uint8x4' }, 1: { 2: 'sint8x2', 4: 'sint8x4' },
  2: { 2: 'uint16x2', 4: 'uint16x4' }, 3: { 2: 'sint16x2', 4: 'sint16x4' },
  4: { 2: 'unorm8x2', 4: 'unorm8x4' }, 5: { 2: 'snorm8x2', 4: 'snorm8x4' },
  6: { 2: 'unorm16x2', 4: 'unorm16x4' }, 7: { 2: 'snorm16x2', 4: 'snorm16x4' },
  8: { 2: 'float16x2', 4: 'float16x4' },
  9: { 1: 'float32', 2: 'float32x2', 3: 'float32x3', 4: 'float32x4' },
  10: { 1: 'uint32', 2: 'uint32x2', 3: 'uint32x3', 4: 'uint32x4' },
  11: { 1: 'sint32', 2: 'sint32x2', 3: 'sint32x3', 4: 'sint32x4' },
};
const filters = ['nearest', 'linear'];
const addressModes = ['repeat', 'mirror-repeat', 'clamp-to-edge', 'clamp-to-edge', 'clamp-to-edge',
  'clamp-to-edge', 'repeat', 'clamp-to-edge'];
function samplerFor(min, mag, mip, u, v, lodMax) {
  const key = (min & 1) | (mag & 1) << 1 | (mip & 1) << 2 | (u & 7) << 3 | (v & 7) << 6 | (lodMax & 0xffff) << 9;
  let sampler = samplers.get(key);
  if (!sampler) {
    sampler = device.createSampler({ minFilter: filters[min & 1], magFilter: filters[mag & 1],
      mipmapFilter: filters[mip & 1], addressModeU: addressModes[u & 7], addressModeV: addressModes[v & 7],
      lodMinClamp: 0, lodMaxClamp: lodMax });
    samplers.set(key, sampler);
  }
  return sampler;
}

// The draw loop runs ~20k times a second, so decoding a draw allocates
// nothing: its pipeline words (everything but per-draw offsets, viewport,
// scissor and stencil reference) go to a scratch array and are looked up
// by hash, compared word for word; a descriptor object is built only on a miss.
const topologies = ['triangle-list', 'triangle-strip', 'line-list', 'line-strip', 'point-list'];
const pipelineWords = new Uint32Array(256);
let pipelineLength = 0;
const formatIds = new Map();
function formatId(format) {
  let id = formatIds.get(format);
  if (id === undefined) formatIds.set(format, id = formatIds.size + 1);
  return id;
}
function hashWords(words, length, seed) {
  let hash = seed | 0;
  for (let i = 0; i < length; ++i) hash = Math.imul(hash ^ words[i], 16777619);
  return hash & 0x3fffffff;
}
function sameWords(stored, words, length) {
  if (stored.length !== length) return false;
  for (let i = 0; i < length; ++i) if (stored[i] !== words[i]) return false;
  return true;
}
function recipeKey({ schema, vsHash, fsHash, stateWords, targetFormat, depthFormat }) {
  return JSON.stringify([schema, vsHash, fsHash, stateWords, targetFormat, depthFormat]);
}

function startSession(title) {
  titleId = title;
  const gen = sessionGen;
  if (title) prewarm(gen).catch(error => {
    if (gen !== sessionGen) return;
    log(`[gxm-scene] pre-warm failed: ${error.message}`);
  });
}

async function prewarm(gen) {
  const recipes = await compiler.loadPipelineRecipes(titleId);
  let index = 0;
  async function run() {
    while (gen === sessionGen && index < recipes.length) {
      const recipe = recipes[index++];
      const { schema, vsHash, fsHash, targetFormat, depthFormat, stateWords, recipeKey: key } = recipe;
      if (schema !== 1 || prewarmedPipelines.has(key) || !Array.isArray(stateWords)
          || stateWords.length + 4 > pipelineWords.length || key !== recipeKey(recipe)) continue;
      try {
        const [vertex, fs] = await Promise.all([loadProgram(vsHash, false, gen), loadProgram(fsHash, true, gen)]);
        if (gen !== sessionGen || !vertex || !fs || prewarmedPipelines.has(key)) continue;
        const w = Uint32Array.of(0, 0, ...stateWords);
        const fragment = fragmentFor(targetFormat, fs, w[5], w[6]);
        await startPipeline(key, pipelineDescriptor(w, targetFormat, depthFormat, vertex, fragment), gen);
      } catch (error) {
        if (gen === sessionGen) log(`[gxm-scene] pre-warm skipped: ${error.message}`);
      }
    }
  }
  const concurrency = 4;
  await Promise.all(Array.from({ length: Math.min(concurrency, recipes.length) }, run));
}

function startPipeline(key, descriptor, gen, recipe) {
  const entry = {};
  entry.promise = device.createRenderPipelineAsync(descriptor).then(pipeline => {
    checkSession(gen);
    entry.pipeline = pipeline;
    ++stats.pipelines;
    if (recipe) {
      unsaved.set(key, recipe);
      if (!saveTimer) saveTimer = setTimeout(saveRecipes, 500);
    }
    return pipeline;
  }, error => {
    if (gen === sessionGen && key) prewarmedPipelines.delete(key);
    throw error;
  });
  if (key) prewarmedPipelines.set(key, entry);
  return entry.promise;
}

let lastPipelineEntry = null;
const resolvedPipelines = [];
function cachedPipeline(targetFormat, depthFormat, prepare) {
  pipelineWords[pipelineLength++] = formatId(targetFormat);
  pipelineWords[pipelineLength++] = depthFormat ? formatId(depthFormat) : 0;
  if (lastPipelineEntry && sameWords(lastPipelineEntry.words, pipelineWords, pipelineLength))
    return lastPipelineEntry;
  const key = hashWords(pipelineWords, pipelineLength, 0x811c9dc5);
  let bucket = pipelines.get(key);
  if (bucket) {
    for (let i = 0; i < bucket.length; ++i)
      if (sameWords(bucket[i].words, pipelineWords, pipelineLength))
        return lastPipelineEntry = bucket[i];
  } else pipelines.set(key, bucket = []);

  const words = pipelineWords.slice(0, pipelineLength);
  const vertex = programs.get(words[0]), fs = programs.get(words[1]);
  const fragment = fragmentFor(targetFormat, fs, words[5], words[6]);
  if (!vertex || !fragment) throw new Error(`draw with unregistered program ${words[0]}/${words[1]}`);
  const entry = { words, vertex, fragment, pipeline: null, promise: null };
  const recipe = vertex.hash && fs.hash ? { schema: 1, vsHash: vertex.hash, fsHash: fs.hash,
    stateWords: Array.from(words.subarray(2, words.length - 2)), targetFormat, depthFormat } : null;
  const stable = recipe && recipeKey(recipe);
  const warm = stable && prewarmedPipelines.get(stable);
  if (warm?.pipeline) entry.pipeline = warm.pipeline;
  else if (prepare) {
    const pending = warm?.promise ?? startPipeline(stable,
      pipelineDescriptor(words, targetFormat, depthFormat, vertex, fragment), sessionGen, recipe);
    entry.promise = pending.then(pipeline => {
      entry.pipeline = pipeline;
      entry.promise = null;
    });
  } else {
    // Direct synchronous callers without a preflight.
    entry.pipeline = device.createRenderPipeline(pipelineDescriptor(words, targetFormat, depthFormat, vertex, fragment));
    ++stats.pipelines;
  }
  bucket.push(entry);
  return lastPipelineEntry = entry;
}

function readPipelineWords(words, cursor) {
  pipelineLength = 0;
  for (let i = 0; i < drawStateWords; ++i) pipelineWords[pipelineLength++] = words[cursor++];
  ++cursor; // stencil reference
  const streams = words[cursor++];
  if (streams > streamOffsets.length) throw new Error('invalid GXM stream count');
  pipelineWords[pipelineLength++] = streams;
  for (let i = 0; i < streams; ++i, cursor += 3) pipelineWords[pipelineLength++] = words[cursor];
  const attributes = words[cursor++];
  if (pipelineLength + attributes * attributeWords + 4 > pipelineWords.length)
    throw new Error('invalid GXM attribute count');
  pipelineWords[pipelineLength++] = attributes;
  for (let i = 0; i < attributes * attributeWords; ++i) pipelineWords[pipelineLength++] = words[cursor++];
  pipelineWords[pipelineLength++] = words[cursor]; // index size
  return cursor;
}

function describePipeline(w) {
  const d = { vs: w[0], fs: w[1], cull: w[2], topology: topologies[w[3]], blend: Array.from(w.subarray(4, 11)),
    fragmentDisabled: w[11] !== 0, depthFunc: w[12], depthWrite: w[13] !== 0,
    stencilFront: Array.from(w.subarray(14, 18)), stencilBack: Array.from(w.subarray(18, 22)),
    stencilReadMask: w[22], stencilWriteMask: w[23], streams: [], attributes: [] };
  let i = drawStateWords;
  const streams = w[i++];
  if (i + streams >= w.length) throw new Error('invalid GXM stream count');
  for (let n = 0; n < streams; ++n) d.streams.push({ stride: w[i++] });
  const attributes = w[i++];
  if (i + attributes * attributeWords >= w.length) throw new Error('invalid GXM attribute count');
  for (let n = 0; n < attributes; ++n)
    d.attributes.push({ location: w[i++], stream: w[i++], offset: w[i++], format: w[i++], components: w[i++] });
  d.indexSize = w[i++];
  return d;
}

function blendComponent(func, src, dst) {
  const operation = blendOps[func];
  if (operation === 'min' || operation === 'max')
    return { operation, srcFactor: 'one', dstFactor: 'one' };
  return { operation, srcFactor: blendFactors[src], dstFactor: blendFactors[dst] };
}

function pipelineDescriptor(words, targetFormat, depthFormat, vertex, fragment) {
  const d = describePipeline(words);
  const buffers = d.streams.map(stream => ({ arrayStride: stream.stride, stepMode: 'vertex', attributes: [] }));
  for (const a of d.attributes) {
    const format = vertexFormats[a.format]?.[a.components];
    if (!format) throw new Error(`unsupported vertex attribute ${a.format}x${a.components}`);
    buffers[a.stream].attributes.push({ shaderLocation: a.location, offset: a.offset, format });
  }
  const colorMask = d.blend[0];
  let writeMask = (colorMask & 2 ? 1 : 0) | (colorMask & 4 ? 2 : 0) | (colorMask & 8 ? 4 : 0) | (colorMask & 1 ? 8 : 0);
  const [, colorFunc, alphaFunc, colorSrc, colorDst, alphaSrc, alphaDst] = d.blend;
  if (fragment.loweredBlend) writeMask &= fragment.loweredBlend.writeMask;
  const blend = colorFunc || alphaFunc ? {
    color: blendComponent(colorFunc, colorSrc, colorDst),
    alpha: blendComponent(alphaFunc, alphaSrc, alphaDst),
  } : fragment.loweredBlend?.blend;
  const face = s => ({ compare: compareFuncs[s[0]], failOp: stencilOps[s[1]],
    depthFailOp: stencilOps[s[2]], passOp: stencilOps[s[3]] });
  const hasStencil = depthFormat === 'depth24plus-stencil8';
  if (traceShaders) log(`[gxm-trace] pipeline vs=${d.vs} fs=${d.fs} mask=${colorMask} fragmentDisabled=${d.fragmentDisabled} blend=${JSON.stringify(d.blend)} depth=${depthFormat} func=${d.depthFunc} write=${d.depthWrite} cull=${d.cull} topology=${d.topology} stencil=${JSON.stringify(d.stencil ?? null)}`);
  return {
    layout: pipelineLayout(vertex, fragment),
    vertex: { module: vertex.module, entryPoint: 'main_vs', buffers },
    fragment: { module: fragment.module, entryPoint: 'main_fs',
      targets: [{ format: targetFormat, writeMask: d.fragmentDisabled ? 0 : writeMask, ...(blend ? { blend } : {}) }] },
    primitive: { topology: d.topology, cullMode: ['none', 'back', 'front'][d.cull] ?? 'none',
      ...(unclippedDepth ? { unclippedDepth: true } : {}),
      frontFace: 'ccw', ...(d.topology.endsWith('strip') ? { stripIndexFormat: d.indexSize === 2 ? 'uint16' : 'uint32' } : {}) },
    ...(depthFormat ? { depthStencil: { format: depthFormat, depthWriteEnabled: d.depthWrite,
      depthCompare: compareFuncs[d.depthFunc],
      ...(hasStencil ? { stencilFront: face(d.stencilFront), stencilBack: face(d.stencilBack),
        stencilReadMask: d.stencilReadMask, stencilWriteMask: d.stencilWriteMask } : {}) } } : {}),
  };
}

function ensureSceneBuffer(slot, size) {
  if (size <= slot.size) return;
  const limit = device.limits.maxBufferSize;
  if (size > limit) throw new RangeError(`scene of ${size} bytes exceeds the GPU buffer limit (${limit})`);
  slot.buffer?.destroy();
  slot.size = Math.min(limit, Math.max(1 << 20, 2 ** Math.ceil(Math.log2(size))));
  slot.buffer = device.createBuffer({ size: slot.size, usage: GPUBufferUsage.VERTEX
    | GPUBufferUsage.INDEX | GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  clearBufferGroups(slot);
}

function clearBufferGroups(slot) {
  slot.groups.clear();
  slot.lastKey = -1;
  slot.lastGroup = null;
}

function bufferGroupFor(vsSize, fsSize) {
  const slot = ring[slotIndex];
  const key = vsSize * 0x1000000 + fsSize;
  if (key === slot.lastKey) return slot.lastGroup;
  const sceneBuffer = slot.buffer;
  let group = slot.groups.get(key);
  if (!group) {
    ++stats.bindGroups;
    group = device.createBindGroup({ layout: layouts.buffers, entries: [
      { binding: 0, resource: { buffer: sceneBuffer, size: 48 } },
      { binding: 1, resource: { buffer: sceneBuffer, size: 32 } },
      { binding: 2, resource: { buffer: sceneBuffer, size: Math.max(16, vsSize) } },
      { binding: 3, resource: { buffer: sceneBuffer, size: Math.max(16, fsSize) } },
    ] });
    slot.groups.set(key, group);
  }
  slot.lastKey = key;
  slot.lastGroup = group;
  return group;
}

// What textures sample of a target: its texture, or a downscaled surface's
// filtered image; `renderScale` texels per surface texel either way.
function sampled(target) {
  return target.scale === target.renderScale ? target : target.resolved;
}
function ensureResolved(encoder, target) {
  if (target.scale === target.renderScale || !target.resolvedDirty) return;
  if (!target.resolved) {
    const texture = device.createTexture({
      size: [target.width * target.renderScale, target.height * target.renderScale], format: target.gpuFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    target.resolved = { gen: nextGen++, texture, view: texture.createView() };
  }
  const { pipeline } = rescalePipeline(target.gpuFormat, target.scale, target.renderScale);
  target.resolveGroup = drawRescale(encoder, pipeline, target.view, target.resolved.view, target.resolveGroup);
  target.resolvedDirty = false;
}
function drawRescale(encoder, pipeline, source, view, group) {
  group ??= device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: source }] });
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }] });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.draw(3);
  pass.end();
  return group;
}
function textureResource(id) {
  if (!(id & 0x80000000)) return textures.get(id);
  const target = targets.get((id & 0x3fffffff) * 4);
  if (!target) {
    warnOnce('texture aliases a render target that was never rendered');
    return;
  }
  target.batch = batchId;
  return id & 0x40000000 ? target.snapshot : sampled(target);
}

// Compact the declared units in binding order. A generation identifies the
// actual view (including resolved targets and pre-pass snapshots), even if
// a producer id has been reused. Same-view uploads keep the binding valid.
const unitSites = new Int32Array(32), groupWords = new Uint32Array(16 * 8);
const groupViews = new Array(16);
const defaultSamplerWords = [0, 0, 0, 2, 2, 0];
function textureGroupFor(stage, mask, words) {
  if (!mask) return layouts.emptyGroup;
  let length = 0;
  for (let bits = mask; bits; bits &= bits - 1) {
    const unit = 31 - Math.clz32(bits & -bits);
    const at = unitSites[stage * 16 + unit];
    const resource = at && textureResource(words[at + 1]);
    groupWords[length++] = unit;
    if (resource) {
      resource.batch = batchId;
      groupViews[unit] = resource.view;
      groupWords[length++] = resource.gen;
      for (let i = 2; i < textureUnitWords; ++i) groupWords[length++] = words[at + i];
    } else {
      groupViews[unit] = layouts.dummyView;
      groupWords[length++] = 0;
      groupWords.set(defaultSamplerWords, length);
      length += defaultSamplerWords.length;
    }
  }
  const key = hashWords(groupWords, length, stage + 1);
  const cached = textureGroups.get(key);
  if (cached && cached.stage === stage && sameWords(cached.words, groupWords, length)) {
    if (textureGroups.size >= groupLimit - 64 && cached.batch !== batchId) {
      textureGroups.delete(key);
      textureGroups.set(key, cached);
      cached.batch = batchId;
    }
    return cached.group;
  }
  const entries = [];
  for (let i = 0; i < length; i += textureUnitWords) {
    const unit = groupWords[i];
    entries.push({ binding: unit * 2, resource: groupViews[unit] },
      { binding: unit * 2 + 1, resource: samplerFor(groupWords[i + 2], groupWords[i + 3],
        groupWords[i + 4], groupWords[i + 5], groupWords[i + 6], groupWords[i + 7]) });
  }
  ++stats.bindGroups;
  const group = device.createBindGroup({ layout: textureLayout(stage, mask), entries });
  // A hash collision must neither reuse nor evict the unrelated binding.
  if (cached) return group;
  if (textureGroups.size === groupLimit) textureGroups.delete(textureGroups.keys().next().value);
  textureGroups.set(key, { stage, words: groupWords.slice(0, length), group, batch: batchId });
  return group;
}

// These pipelines depend only on device formats and scale, so they can be
// shared across sessions. A failed compile must not poison the next lookup.
function compileHelper(cache, key, module, format, writeMask = 0xf) {
  const descriptor = { layout: 'auto', vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format, writeMask }] },
    primitive: { topology: 'triangle-list' } };
  let compiled = null;
  const entry = {
    get pipeline() {
      if (!compiled) {
        compiled = device.createRenderPipeline(descriptor);
        entry.promise = null;
      }
      return compiled;
    },
  };
  entry.promise = device.createRenderPipelineAsync(descriptor).then(pipeline => {
    compiled ??= pipeline;
    entry.promise = null;
  }, error => {
    if (compiled) return;
    cache.delete(key);
    throw error;
  });
  cache.set(key, entry);
  return entry;
}

// WRITE_TEXELS: the guest texels are uploaded at surface size and drawn
// into the target at its scale (nearest), discarding texels the mask leaves
// out. Transfers are rare; the per-write objects are released after submit.
const texelWritePipelines = new Map();
function texelWritePipeline(format) {
  let pipeline = texelWritePipelines.get(format);
  if (!pipeline) {
    const module = device.createShaderModule({ code: `
      struct Rect { origin: vec2u, scale: u32, masked: u32 };
      @group(0) @binding(0) var<uniform> rect: Rect;
      @group(0) @binding(1) var texels: texture_2d<f32>;
      @group(0) @binding(2) var mask: texture_2d<f32>;
      @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
        let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
        return vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0);
      }
      @fragment fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
        let texel = vec2u(position.xy) / rect.scale - rect.origin;
        if (rect.masked != 0u && textureLoad(mask, texel, 0).r < 0.5) { discard; }
        return textureLoad(texels, texel, 0);
      }` });
    pipeline = compileHelper(texelWritePipelines, format, module, format);
  }
  return pipeline;
}
function writeTexels(encoder, target, x, y, width, height, data, dataOffset, maskOffset) {
  const bytes = texelBytes[target.gpuFormat];
  if (!bytes) throw new Error(`texel write into a ${target.gpuFormat} render target`);
  const upload = (format, texel, offset) => {
    const texture = device.createTexture({ size: [width, height], format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    transientTextures.push(texture);
    device.queue.writeTexture({ texture }, data.subarray(offset, offset + width * height * texel),
      { bytesPerRow: width * texel }, [width, height]);
    return texture;
  };
  const texels = upload(target.gpuFormat, bytes, dataOffset);
  const masked = maskOffset !== 0xffffffff;
  const mask = masked ? upload('r8unorm', 1, maskOffset) : texels;
  const uniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
  stagingBuffers.push(uniform);
  new Uint32Array(uniform.getMappedRange()).set([x, y, target.scale, masked ? 1 : 0]);
  uniform.unmap();
  const { pipeline } = texelWritePipeline(target.gpuFormat);
  const full = !masked && x === 0 && y === 0 && width === target.width && height === target.height;
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.view,
    loadOp: target.fresh || full ? 'clear' : 'load', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: uniform } },
    { binding: 1, resource: texels.createView() },
    { binding: 2, resource: mask.createView() },
  ] }));
  const s = target.scale;
  pass.setViewport(0, 0, target.gpuWidth, target.gpuHeight, 0, 1);
  pass.setScissorRect(x * s, y * s, width * s, height * s);
  pass.draw(3);
  pass.end();
  target.fresh = false;
  target.resolvedDirty = true;
}

function capacityFor(kind) {
  if (gpuQueue.hasCapacity()) return true;
  if (kind === 'scene') ++stats.throttledScenes;
  if (kind === 'present') ++stats.throttledPresents;
  const now = performance.now();
  if (now - throttleReportedAt >= 5000) {
    throttleReportedAt = now;
    const queue = gpuQueue.snapshot();
    log(`[gxm-scene] GPU back-pressure: ${queue.inFlight} submissions queued (max ${maxInFlight}); waiting, preserving scene data`);
    try {
      globalThis.vita3kWebOnGxmThrottle?.({ ...queue, throttledScenes: stats.throttledScenes });
    } catch {}
  }
  return false;
}

// The C++ writer stays alive until the exact same stream is accepted.
export function waitForCapacity() { return gpuQueue.waitForCapacity(); }
export function hasCapacityForScene() { return capacityFor('scene'); }
export function supportsSharedUploads() { return sharedUploads; }

// Only this producer submits. Starting an encoder reserves the next queue
// submission until a flush. Queue writes after submit are ordered even when
// the ring wraps before the GPU completion callback has run.
function encoderForBatch() {
  return batchEncoder ??= device.createCommandEncoder();
}

function retireAttachments(target) {
  if (target.snapshot) transientTextures.push(target.snapshot.texture);
  if (target.fragColor) transientTextures.push(target.fragColor.texture);
  if (target.resolved) transientTextures.push(target.resolved.texture);
  if (target.guestCopy) transientTextures.push(target.guestCopy);
}

const activeReadbacks = new Set();
let frameDelivery;

export async function terminate() {
  flushBatch();
  if (frameDelivery || activeReadbacks.size)
    await Promise.all([frameDelivery, ...Array.from(activeReadbacks, r => r.done)]);
  if (gpuQueue.failure) throw gpuQueue.failure;
  return releaseSession();
}

// Start maps concurrently, but deliver frames in acceptance order. Queue
// failure must wake waiters even if the device never settles mapAsync.
function mapReadback(buffer, copy, consume, previous) {
  const readback = { buffer, copy };
  activeReadbacks.add(readback);
  const mapped = new Promise((resolve, reject) => {
    readback.reject = reject;
    buffer.mapAsync(GPUMapMode.READ).then(resolve, reject);
  });
  readback.done = (previous ? Promise.all([previous, mapped]) : mapped).then(() => {
    if (gpuQueue.failure) throw gpuQueue.failure;
    consume(new Uint8Array(buffer.getMappedRange()));
  }).finally(() => {
    if (activeReadbacks.delete(readback) && copy) {
      buffer.destroy();
      copy.destroy();
    }
  });
  return readback.done;
}

function releaseSession() {
  ++sessionGen;
  const saving = saveRecipes();
  for (const reject of pendingScenes) reject(gpuQueue.failure ?? new Error('GXM session ended'));
  pendingScenes.clear();
  prewarmedPrograms.clear();
  prewarmedPipelines.clear();
  resolvedPipelines.length = 0;
  for (const buffer of readbackBuffers.values()) buffer.destroy();
  readbackBuffers.clear();
  for (const target of targets.values()) retireAttachments(target);
  for (const resources of [targets, textures, depthSurfaces, depthScratch]) {
    for (const entry of resources.values()) entry.texture.destroy();
    resources.clear();
  }
  for (const texture of transientTextures) texture.destroy();
  transientTextures.length = 0;
  downscaledTargets = 0;
  programs.clear();
  pipelines.clear();
  lastPipelineEntry = null;
  textureGroups.clear();
  nextGen = 1;
  groupViews.fill(null);
  resetPassState();
  return saving;
}

function releaseBatch() {
  clearTimeout(idleTimer);
  idleTimer = batchEncoder = null;
  if (batchOffset) slotIndex = (slotIndex + 1) % ring.length;
  batchOffset = batchScenes = 0;
  ++batchId;
  for (const buffer of stagingBuffers) buffer.destroy();
  for (const texture of transientTextures) texture.destroy();
  stagingBuffers.length = transientTextures.length = 0;
}

function flushBatch() {
  if (!batchEncoder) return;
  try {
    gpuQueue.submit([batchEncoder.finish()]);
    releaseBatch();
  } catch (error) {
    gpuQueue.fail(error);
    throw error;
  }
}

function flushIdle() {
  const remaining = idleMs - (performance.now() - lastSceneAt);
  if (remaining > 1 && batchEncoder) {
    idleTimer = setTimeout(flushIdle, remaining);
    return;
  }
  try { flushBatch(); }
  catch (error) { gpuQueue.fail(error); }
}

export function trySubmitScene(words, bufData, texData, prepared = false) {
  if (!hasCapacityForScene()) return false;
  const started = performance.now();
  try {
    if (words[0] !== 0x32535847) throw new Error('unknown GXM scene stream');
    const rollover = batchOffset > 0 && batchOffset + bufData.byteLength > ring[slotIndex].size;
    if (batchEncoder && (batchScenes >= maxBatchScenes || rollover || (prepared ? preparedConflict : scanScene(words, false)))) {
      flushBatch();
      // Flushing the preceding scenes may have filled the last slot.
      if (!hasCapacityForScene()) return false;
    }
    const slot = ring[slotIndex];
    if (bufData.byteLength) {
      ensureSceneBuffer(slot, bufData.byteLength);
      const uploadStart = performance.now();
      device.queue.writeBuffer(slot.buffer, batchOffset, bufData);
      stats.uploadMs += performance.now() - uploadStart;
    }
    encodeCommands(encoderForBatch(), words, bufData, texData, slot.buffer, batchOffset, prepared);
    batchOffset += Math.ceil(bufData.byteLength / alignment) * alignment;
    idleTimer ??= setTimeout(flushIdle, idleMs);
    ++batchScenes;
    ++stats.scenes;
    stats.sceneBytes += bufData.byteLength + texData.byteLength;
    return true;
  } catch (error) {
    gpuQueue.fail(error);
    throw error;
  } finally {
    const now = performance.now();
    lastSceneAt = now;
    stats.submitMs += now - started;
    if (now - statsReportedAt >= 5000) {
      statsReportedAt = now;
      log(`[gxm-scene] stats ${JSON.stringify({ ...stats, submitMs: Math.round(stats.submitMs),
        device: deviceState, ...gpuQueue.snapshot(),
        adapter: `${deviceInfo.vendor} ${deviceInfo.architecture}`.trim(),
        targets: targets.size, textures: textures.size, pipelinesCached: pipelines.size, groupsCached: textureGroups.size })}`);
    }
  }
}

// Splits a draw whose fragment program reads the current color (see DRAW)
// into parts whose triangles do not overlap one another, in draw order.
// Returns the part count; part k is triangles partStarts[k] up to
// partStarts[k + 1]. Positions: the lowest-location float attribute with two
// or more components, read from the scene payload. Only flat draws (one z for
// every vertex) split: any projection maps a plane to the screen keeping
// which triangles overlap, which a 3D mesh's x, y do not tell. Persona 4
// Golden's menus layer translucent quads in one draw.
const partStarts = new Uint32Array(65);
const triangleStride = 10; // three xy pairs followed by minX, minY, maxX, maxY
const partTriangles = new Float32Array(triangleStride * 256);
const kMaxPartTriangles = 4096;
function drawParts(data, indexOffset, indexSize, indexCount, streamOffsets, w) {
  const topology = w[3], cull = w[2];
  // Strip parts must begin at even triangles to keep their winding.
  if (topology > 1 || (topology === 1 && cull !== 0)) return 1;
  const triangles = topology === 0 ? Math.floor(indexCount / 3) : indexCount - 2;
  if (triangles < 2 || triangles > kMaxPartTriangles) return 1;
  let i = 24;
  const streamCount = w[i++], strides = i;
  i += streamCount;
  let position = -1, location = Infinity;
  for (let n = w[i++]; n > 0; --n, i += 5)
    if (w[i + 3] === 9 /* F32 */ && w[i + 4] >= 2 && w[i] < location) { location = w[i]; position = i; }
  if (position < 0) return 1;
  const stream = w[position + 1], stride = w[strides + stream], base = streamOffsets[stream] + w[position + 2];
  const flat = w[position + 4] < 3;
  const start = data.byteOffset + base, indexStart = data.byteOffset + indexOffset;
  const positions = ((start | stride) & 3) === 0
    ? new Float32Array(data.buffer, start, Math.floor((data.byteLength - base) / 4)) : null;
  const indices = indexStart % indexSize ? null : indexSize === 2
    ? new Uint16Array(data.buffer, indexStart, indexCount) : new Uint32Array(data.buffer, indexStart, indexCount);
  const view = positions && indices ? null : new DataView(data.buffer, data.byteOffset, data.byteLength);
  const p = partTriangles;
  let parts = 0, inPart = 0, z = NaN;
  let partMinX = Infinity, partMinY = Infinity, partMaxX = -Infinity, partMaxY = -Infinity;
  partStarts[0] = 0;
  for (let t = 0; t < triangles; ++t) {
    const k = topology === 0 ? t * 3 : t;
    if (inPart === partTriangles.length / triangleStride) {
      // A full part ends here (strips: at an even triangle).
      if (parts + 1 >= partStarts.length - 1) return 1;
      const keep = topology === 1 && (t & 1) ? 1 : 0;
      partStarts[++parts] = t - keep;
      partTriangles.copyWithin(0, (inPart - keep) * triangleStride, inPart * triangleStride);
      inPart = keep;
      partMinX = partMinY = Infinity; partMaxX = partMaxY = -Infinity;
    }
    const at = inPart * triangleStride;
    for (let v = 0; v < 3; ++v) {
      const index = indices ? indices[k + v] : indexSize === 2
        ? view.getUint16(indexOffset + (k + v) * 2, true) : view.getUint32(indexOffset + (k + v) * 4, true);
      const offset = index * stride;
      let vz;
      if (positions) {
        const word = offset / 4;
        if (word + (flat ? 2 : 3) > positions.length) throw new RangeError('invalid GXM position range');
        p[at + v * 2] = positions[word];
        p[at + v * 2 + 1] = positions[word + 1];
        if (flat) continue;
        vz = positions[word + 2];
      } else {
        p[at + v * 2] = view.getFloat32(base + offset, true);
        p[at + v * 2 + 1] = view.getFloat32(base + offset + 4, true);
        if (flat) continue;
        vz = view.getFloat32(base + offset + 8, true);
      }
      if (t === 0 && v === 0) z = vz;
      else if (vz !== z) return 1;
    }
    let minX = p[at], minY = p[at + 1], maxX = minX, maxY = minY;
    for (let j = at + 2; j < at + 6; j += 2) {
      const x = p[j], y = p[j + 1];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    p[at + 6] = minX; p[at + 7] = minY;
    p[at + 8] = maxX; p[at + 9] = maxY;
    let overlaps = false;
    if (inPart) {
      // Keep the most recent triangle outside the running bounds. A quad's
      // second triangle shares the first one's box, even in a disjoint row.
      const first = minX < partMaxX && maxX > partMinX && minY < partMaxY && maxY > partMinY ? 0 : at - triangleStride;
      for (let other = first; other < at; other += triangleStride) {
        if (minX < p[other + 8] && maxX > p[other + 6] && minY < p[other + 9] && maxY > p[other + 7]
            && trianglesOverlap(p, at, other)) {
          overlaps = true;
          break;
        }
      }
    }
    if (overlaps && topology === 1 && (t & 1)) {
      // An odd strip triangle starts no part: the new part begins one
      // triangle early, so that triangle must not overlap this one.
      if (inPart < 2 || trianglesOverlap(p, at - triangleStride, at)) return 1;
      if (parts + 1 >= partStarts.length - 1) return 1;
      partStarts[++parts] = t - 1;
      p.copyWithin(0, at - triangleStride, at + triangleStride);
      inPart = 1;
      partMinX = partMinY = Infinity; partMaxX = partMaxY = -Infinity;
    } else if (overlaps) {
      if (parts + 1 >= partStarts.length - 1) return 1;
      partStarts[++parts] = t;
      p.copyWithin(0, at, at + triangleStride);
      inPart = 0;
      partMinX = partMinY = Infinity; partMaxX = partMaxY = -Infinity;
    }
    if (inPart) {
      const prev = (inPart - 1) * triangleStride;
      if (p[prev + 6] < partMinX) partMinX = p[prev + 6];
      if (p[prev + 7] < partMinY) partMinY = p[prev + 7];
      if (p[prev + 8] > partMaxX) partMaxX = p[prev + 8];
      if (p[prev + 9] > partMaxY) partMaxY = p[prev + 9];
    }
    ++inPart;
  }
  partStarts[++parts] = triangles;
  return parts;
}
// Whether two triangles (x, y triples at a and b) share interior area:
// separating axis test on their six edge normals. Shared edges, degenerate
// triangles and anything not finite do not overlap.
function trianglesOverlap(t, a, b) {
  for (let side = 0; side < 2; ++side) {
    const s = side ? b : a;
    for (let e = 0; e < 3; ++e) {
      const x0 = t[s + e * 2], y0 = t[s + e * 2 + 1];
      const next = e === 2 ? s : s + e * 2 + 2;
      const x1 = t[next], y1 = t[next + 1];
      const nx = y0 - y1, ny = x1 - x0;
      const lenSq = nx * nx + ny * ny;
      if (!(lenSq > 1e-12)) return false;
      let minA = Infinity, maxA = -Infinity, minB = Infinity, maxB = -Infinity;
      for (let v = 0; v < 3; ++v) {
        const pa = t[a + v * 2] * nx + t[a + v * 2 + 1] * ny, pb = t[b + v * 2] * nx + t[b + v * 2 + 1] * ny;
        if (pa < minA) minA = pa;
        if (pa > maxA) maxA = pa;
        if (pb < minB) minB = pb;
        if (pb > maxB) maxB = pb;
      }
      const epsilon = 1e-3 * Math.sqrt(lenSq); // a thousandth of a unit along the normal
      if (!(maxA > minB + epsilon && maxB > minA + epsilon)) return false;
    }
  }
  return true;
}

const drawStateWords = 24, attributeWords = 5, textureUnitWords = 8;
// Both lookaheads skip the variable-length draw descriptor by its counts.
function drawUnitsAt(words, cursor) {
  cursor += drawStateWords + 1; // pipeline state, stencil reference
  cursor += 1 + words[cursor] * 3;
  cursor += 1 + words[cursor] * attributeWords;
  return cursor + 3 + 4 + 4 + 6; // index, viewport, scissor, uniform bindings
}

// The producer retains this stream until acceptance. Retries reuse the same
// draw entries, including after a flush fills the last submission slot.
let preparedConflict = false, pendingCompiles = null;
export function prepareScenePipelines(words) {
  if (gpuQueue.failure) throw gpuQueue.failure;
  try {
    if (words[0] !== 0x32535847) throw new Error('unknown GXM scene stream');
    preparedConflict = scanScene(words, true);
    if (!pendingCompiles) return null;
    return waitForPipelines(pendingCompiles, sessionGen);
  } catch (error) {
    if (pendingCompiles) Promise.allSettled(pendingCompiles);
    gpuQueue.fail(error);
    throw error;
  } finally {
    pendingCompiles = null;
  }
}

async function waitForPipelines(promises, gen) {
  let cancel;
  const ended = new Promise((_, reject) => { cancel = reject; });
  pendingScenes.add(cancel);
  try {
    await Promise.race([Promise.all(promises), ended]);
    checkSession(gen);
  } catch (error) {
    if (gen === sessionGen) gpuQueue.fail(error);
    throw error;
  } finally {
    pendingScenes.delete(cancel);
  }
}

function preparePipeline(entry) {
  if (!entry.promise) return;
  (pendingCompiles ??= new Set()).add(entry.promise);
  if (batchEncoder) flushBatch();
}

// writeTexture runs on the queue ahead of every unsubmitted encoder.
// Preflight the entire scene before writing anything so retry is atomic.
function scanScene(words, prepare) {
  let i = 1, draw = 0, changes, targetFormat, depthFormat = null, conflict = false;
  while (i < words.length) {
    const command = words[i++];
    switch (command) {
    case 1: {
      const address = words[i], guestFormat = words[i + 1], width = words[i + 2], height = words[i + 3];
      const scale = words[i + 13], renderScale = words[i + 14];
      const t = changes?.get(address) ?? targets.get(address);
      const sameSurface = t && t.guestFormat === guestFormat && t.width === width && t.height === height;
      const changed = !sameSurface || t.scale !== scale || t.renderScale !== renderScale;
      if (changed && t?.batch === batchId) conflict = true;
      if (prepare) {
        targetFormat = colorFormat(guestFormat);
        depthFormat = words[i + 4] ? depthFormatFor(words[i + 5]) : null;
        if (changed) {
          if (sameSurface && t.scale !== scale)
            preparePipeline(rescalePipeline(targetFormat, t.scale, scale));
          // Later transfers and passes in this stream see the new target.
          (changes ??= new Map()).set(address, { guestFormat, gpuFormat: targetFormat, width, height, scale, renderScale });
          if (scale !== renderScale) preparePipeline(rescalePipeline(targetFormat, scale, renderScale));
        }
      }
      i += 15;
      break;
    }
    case 2:
      if (prepare) {
        i = readPipelineWords(words, i) + 3 + 4 + 4 + 6;
        const entry = cachedPipeline(targetFormat, depthFormat, true);
        resolvedPipelines[draw++] = entry;
        preparePipeline(entry);
      } else i = drawUnitsAt(words, i);
      i += 1 + words[i] * textureUnitWords;
      break;
    case 3:
      if (textures.get(words[i])?.batch === batchId) conflict = true;
      i += 4 + 2 * (words[i + 3] & 0xffff);
      break;
    case 4: break;
    case 6:
    case 8: {
      const source = changes?.get(words[i + 1]) ?? targets.get(words[i + 1]);
      if (textures.get(words[i])?.batch === batchId || source?.batch === batchId) conflict = true;
      if (prepare && source) {
        const opaque = command === 8;
        const rescale = Math.max(words[i + 4], words[i + 5]) * source.renderScale > (device.limits.maxTextureDimension2D ?? 8192);
        if (rescale || (opaque && !componentSwizzle))
          preparePipeline(regionPipeline(source.gpuFormat, rescale, opaque));
      }
      i += 6;
      break;
    }
    case 7: {
      const target = changes?.get(words[i]) ?? targets.get(words[i]);
      if (target?.batch === batchId) conflict = true;
      if (prepare && target) preparePipeline(texelWritePipeline(target.gpuFormat));
      i += 7;
      break;
    }
    default: throw new Error(`unknown GXM scene command ${command}`);
    }
  }
  return conflict;
}

// GXS2 can interleave mip uploads and draws. Resolve direct surface aliases
// before opening the pass, even on a texture group cache hit. The final
// color read also tells us when scratch depth can be discarded.
function preparePass(encoder, words, cursor, target, maySplit) {
  if (!maySplit && !downscaledTargets) return -1;
  let lastSplit = -1;
  while (cursor < words.length) {
    const command = words[cursor++];
    if (command === 4) break;
    if (command === 3) {
      cursor += 3; // id, width, height
      const levels = words[cursor++] & 0xffff;
      cursor += 2 * levels;
      continue;
    }
    if (command !== 2) throw new Error(`unexpected GXM command ${command} in pass`);
    const split = maySplit && fragmentFor(target.gpuFormat, programs.get(words[cursor + 1]), words[cursor + 5], words[cursor + 6])?.readsColor;
    cursor = drawUnitsAt(words, cursor);
    const units = words[cursor++];
    const end = cursor + units * textureUnitWords;
    for (let i = cursor; downscaledTargets && i < end; i += textureUnitWords) {
      const id = words[i + 1];
      if (id >>> 30 !== 2) continue; // snapshots are copied separately
      const source = targets.get((id & 0x3fffffff) * 4);
      if (source) ensureResolved(encoder, source);
    }
    cursor = end;
    if (split) lastSplit = cursor;
  }
  return lastSplit;
}

const floatBits = new Uint32Array(1);
const floatValue = new Float32Array(floatBits.buffer);
function floatWord(bits) {
  floatBits[0] = bits;
  return floatValue[0];
}

function setGroup(pass, index, group) {
  if (lastGroups[index] !== group) { pass.setBindGroup(index, group); lastGroups[index] = group; }
  else ++stats.stateSkips;
}
function setGroupDyn(pass, group) {
  if (lastGroups[0] !== group || lastDyn[0] !== dynamicOffsets[0] || lastDyn[1] !== dynamicOffsets[1]
      || lastDyn[2] !== dynamicOffsets[2] || lastDyn[3] !== dynamicOffsets[3]) {
    pass.setBindGroup(0, group, dynamicOffsets, 0, 4);
    lastGroups[0] = group;
    lastDyn[0] = dynamicOffsets[0]; lastDyn[1] = dynamicOffsets[1];
    lastDyn[2] = dynamicOffsets[2]; lastDyn[3] = dynamicOffsets[3];
  } else ++stats.stateSkips;
}

function encodeCommands(encoder, words, data, texData, sceneBuffer, base, prepared) {
  let cursor = 1, draw = 0;
  let pass = null, target = null, depth = null, depthMode = 0, lastSplit = -1;
  while (cursor < words.length) {
    const command = words[cursor++];
    switch (command) {
    case 1: { // BEGIN_PASS
      const address = words[cursor++], format = words[cursor++], width = words[cursor++], height = words[cursor++];
      depthMode = words[cursor++];
      const depthFormat = words[cursor++], depthLoad = words[cursor++];
      ++cursor; // force_store is already reflected in depthMode
      const clearDepth = floatWord(words[cursor++]), clearStencil = words[cursor++];
      const depthAddress = words[cursor++], stencilAddress = words[cursor++], snapshot = words[cursor++], scale = words[cursor++], renderScale = words[cursor++];
      target = targetFor(encoder, address, format, width, height, scale, renderScale);
      target.batch = batchId;
      if (snapshot & 1) {
        // A draw samples this target: give it the contents from before the pass.
        ensureResolved(encoder, target);
        const width = target.width * target.renderScale, height = target.height * target.renderScale;
        if (!target.snapshot) {
          const texture = device.createTexture({ size: [width, height], format: target.gpuFormat,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
          target.snapshot = { gen: nextGen++, texture, view: texture.createView() };
        }
        encoder.copyTextureToTexture({ texture: sampled(target).texture }, { texture: target.snapshot.texture },
          [width, height]);
      }
      lastSplit = preparePass(encoder, words, cursor, target, depthMode === 1 && (snapshot & 2) !== 0);
      const passSplits = lastSplit !== -1;
      depth = depthMode ? depthAttachmentFor(target, depthMode, depthFormat, depthAddress, stencilAddress, passSplits) : null;
      // Guest depth contents exist only once this surface was stored.
      const depthKept = depth && depthMode === 2 && !depth.fresh;
      const storeOp = depthMode === 2 || passSplits ? 'store' : 'discard';
      const stencil = depth && depth.format === 'depth24plus-stencil8';
      pass = encoder.beginRenderPass({
        colorAttachments: [{ view: target.view, loadOp: target.fresh ? 'clear' : 'load', storeOp: 'store',
          clearValue: [0, 0, 0, 1] }],
        ...(depth ? { depthStencilAttachment: { view: depth.view,
          depthLoadOp: depthLoad && depthKept ? 'load' : 'clear',
          depthClearValue: clearDepth, depthStoreOp: storeOp,
          ...(stencil ? { stencilLoadOp: depthLoad && depthKept ? 'load' : 'clear',
            stencilClearValue: clearStencil, stencilStoreOp: storeOp } : {}) } } : {}),
      });
      target.fresh = false;
      target.resolvedDirty = true;
      if (depth && depthMode === 2) depth.fresh = false; // mode 2 always stores
      resetPassState();
      break;
    }
    case 2: { // DRAW
      if (!prepared) readPipelineWords(words, cursor);
      const entry = prepared ? resolvedPipelines[draw++] : cachedPipeline(target.gpuFormat, depth?.format ?? null, false);
      cursor += drawStateWords;
      const stencilRef = words[cursor++];
      const streamCount = words[cursor++];
      for (let i = 0; i < streamCount; ++i) {
        ++cursor;
        streamOffsets[i] = words[cursor++];
        streamSizes[i] = words[cursor++];
      }
      cursor += 1 + words[cursor] * attributeWords;
      const indexSize = words[cursor++];
      const indexCount = words[cursor++], indexOffset = words[cursor++];
      const vx = floatWord(words[cursor++]), vy = floatWord(words[cursor++]), vw = floatWord(words[cursor++]), vh = floatWord(words[cursor++]);
      const sx = words[cursor++], sy = words[cursor++], sw = words[cursor++], sh = words[cursor++];
      const vsInfo = words[cursor++], fsInfo = words[cursor++], vsUniforms = words[cursor++], vsUniformSize = words[cursor++],
        fsUniforms = words[cursor++], fsUniformSize = words[cursor++];
      if ((indexSize !== 2 && indexSize !== 4) || indexOffset % indexSize
          || indexOffset + indexCount * indexSize > data.byteLength)
        throw new Error('invalid GXM index range');
      const firstIndex = (base + indexOffset) / indexSize;
      unitSites.fill(0);
      for (let n = words[cursor++]; n > 0; --n) {
        unitSites[words[cursor]] = cursor;
        cursor += textureUnitWords;
      }
      if (!pass) throw new Error('draw outside a pass');
      // Programmable blending: a fragment program that reads the current
      // color samples a copy of the target taken here, so the pass ends,
      // the target is copied and the pass resumes with everything loaded.
      // Where the draw's own triangles overlap, it is drawn in parts, each
      // with a new copy: a later triangle blends over an earlier one.
      const { vertex, fragment, pipeline } = entry;
      const readsColor = fragment.readsColor;
      const strip = entry.words[3] === 1;
      const parts = readsColor ? drawParts(data, indexOffset, indexSize, indexCount, streamOffsets, entry.words) : 1;
      if (readsColor && !target.fragColor) {
        const texture = device.createTexture({ size: [target.gpuWidth, target.gpuHeight], format: target.gpuFormat,
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        target.fragColor = { gen: nextGen++, texture, group: device.createBindGroup({ layout: layouts.fragColor,
          entries: [{ binding: 0, resource: texture.createView() }] }) };
      }
      dynamicOffsets[0] = base + vsInfo; dynamicOffsets[1] = base + fsInfo;
      dynamicOffsets[2] = base + vsUniforms; dynamicOffsets[3] = base + fsUniforms;
      const indexFormat = indexSize === 2 ? 'uint16' : 'uint32';
      const scale = target.renderScale; // viewport and scissor are render pixels
      const vpx = vx * scale, vpy = vy * scale, vpw = Math.max(vw, 0) * scale, vph = Math.max(vh, 0) * scale;
      const scx = sx * scale, scy = sy * scale, scw = sw * scale, sch = sh * scale;
      const buffers = bufferGroupFor(vsUniformSize, fsUniformSize);
      const colorGroup = readsColor ? target.fragColor.group : layouts.emptyGroup;
      const vertexGroup = textureGroupFor(1, vertex.texMask, words);
      const fragmentGroup = textureGroupFor(0, fragment.texMask, words);
      for (let part = 0; part < parts; ++part) {
        if (readsColor) {
          pass.end();
          encoder.copyTextureToTexture({ texture: target.texture }, { texture: target.fragColor.texture },
            [target.gpuWidth, target.gpuHeight]);
          const stencil = depth && depth.format === 'depth24plus-stencil8';
          const storeOp = depthMode === 1 && cursor === lastSplit && part + 1 === parts ? 'discard' : 'store';
          pass = encoder.beginRenderPass({
            colorAttachments: [{ view: target.view, loadOp: 'load', storeOp: 'store' }],
            ...(depth ? { depthStencilAttachment: { view: depth.view, depthLoadOp: 'load', depthStoreOp: storeOp,
              ...(stencil ? { stencilLoadOp: 'load', stencilStoreOp: storeOp } : {}) } } : {}),
          });
          resetPassState();
          ++stats.colorSnapshots;
        }
        if (pipeline !== lastPipeline) { pass.setPipeline(pipeline); lastPipeline = pipeline; }
        else ++stats.stateSkips;
        setGroupDyn(pass, buffers);
        setGroup(pass, 1, colorGroup);
        setGroup(pass, 2, vertexGroup);
        setGroup(pass, 3, fragmentGroup);
        for (let i = 0; i < streamCount; ++i) {
          if (lastVB[i] !== streamOffsets[i] || lastVBSize[i] !== streamSizes[i]) {
            pass.setVertexBuffer(i, sceneBuffer, base + streamOffsets[i], streamSizes[i]);
            lastVB[i] = streamOffsets[i]; lastVBSize[i] = streamSizes[i];
          } else ++stats.stateSkips;
        }
        if (lastIndexSize !== indexSize) {
          pass.setIndexBuffer(sceneBuffer, indexFormat);
          lastIndexSize = indexSize;
        } else ++stats.stateSkips;
        if (lastViewport[0] !== vpx || lastViewport[1] !== vpy || lastViewport[2] !== vpw || lastViewport[3] !== vph) {
          pass.setViewport(vpx, vpy, vpw, vph, 0, 1);
          lastViewport[0] = vpx; lastViewport[1] = vpy; lastViewport[2] = vpw; lastViewport[3] = vph;
        } else ++stats.stateSkips;
        if (lastScissor[0] !== scx || lastScissor[1] !== scy || lastScissor[2] !== scw || lastScissor[3] !== sch) {
          pass.setScissorRect(scx, scy, scw, sch);
          lastScissor[0] = scx; lastScissor[1] = scy; lastScissor[2] = scw; lastScissor[3] = sch;
        } else ++stats.stateSkips;
        if (lastStencil !== stencilRef) { pass.setStencilReference(stencilRef); lastStencil = stencilRef; }
        else ++stats.stateSkips;
        if (parts === 1) pass.drawIndexed(indexCount, 1, firstIndex);
        else {
          const first = partStarts[part], end = partStarts[part + 1];
          if (strip) pass.drawIndexed(end - first + 2, 1, firstIndex + first);
          else pass.drawIndexed((end - first) * 3, 1, firstIndex + first * 3);
        }
      }
      if (parts > 1) stats.drawParts += parts;
      ++stats.draws;
      break;
    }
    case 3: { // TEXTURE: id, width, height, levels (bit 16: RGBA float16 texels), then per level offset,size
      const id = words[cursor++], width = words[cursor++], height = words[cursor++], levelsWord = words[cursor++];
      const levels = levelsWord & 0xffff;
      const format = levelsWord & 0x10000 ? 'rgba16float' : 'rgba8unorm';
      const texelBytes = format === 'rgba16float' ? 8 : 4;
      let entry = textures.get(id);
      // A repeated upload inside one scene cannot suspend midway. Give it
      // a fresh view and retire the old one only after the batch submits.
      if (!entry || entry.batch === batchId || entry.width !== width || entry.height !== height || entry.levels !== levels || entry.format !== format) {
        if (entry) transientTextures.push(entry.texture);
        const texture = device.createTexture({ size: [width, height], format, mipLevelCount: levels,
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        entry = { gen: nextGen++, texture, view: texture.createView(), width, height, levels, format };
        textures.set(id, entry);
      }
      entry.batch = batchId;
      for (let level = 0; level < levels; ++level) {
        const offset = words[cursor++], size = words[cursor++];
        const w = Math.max(1, width >> level), h = Math.max(1, height >> level);
        device.queue.writeTexture({ texture: entry.texture, mipLevel: level },
          texData.subarray(offset, offset + size), { bytesPerRow: w * texelBytes }, [w, h]);
      }
      ++stats.textureUploads;
      break;
    }
    case 6: // REGION: id, target address, x, y, width, height (outside any pass)
    case 8: { // REGION_OPAQUE: the same, with alpha read as 1 (a 1BGR texture over RGBA8)
      const opaque = command === 8;
      const id = words[cursor++], address = words[cursor++], x = words[cursor++], y = words[cursor++], width = words[cursor++], height = words[cursor++];
      const source = targets.get(address);
      const scale = source?.renderScale ?? 1;
      const format = source?.gpuFormat ?? 'rgba8unorm';
      const maxDim = device.limits.maxTextureDimension2D ?? 8192;
      const regionScale = Math.max(1, Math.min(scale, Math.floor(maxDim / Math.max(width, height))));
      const w = Math.min(maxDim, width * regionScale), h = Math.min(maxDim, height * regionScale);
      const rescale = w !== width * scale || h !== height * scale;
      const cw = source ? Math.ceil(Math.min(width, source.width - x) * w / width) : 0;
      const ch = source ? Math.ceil(Math.min(height, source.height - y) * h / height) : 0;
      let entry = textures.get(id);
      // Recreate a clipped copy when the covered extent changes so padding
      // cannot retain pixels from a previous, larger source.
      if (!source || !entry || entry.width !== w || entry.height !== h || entry.format !== format
          || entry.opaque !== opaque || entry.cw !== cw || entry.ch !== ch) {
        if (entry) transientTextures.push(entry.texture);
        const texture = device.createTexture({ size: [w, h], format,
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
        const attachment = texture.createView();
        const view = source && opaque && componentSwizzle
          ? texture.createView({ swizzle: 'rgb1', usage: GPUTextureUsage.TEXTURE_BINDING }) : attachment;
        entry = { gen: nextGen++, texture, view, attachment, width: w, height: h, cw, ch, opaque, format };
        textures.set(id, entry);
      }
      entry.batch = batchId;
      if (!source) {
        // A self-sampling REGION precedes the very first BEGIN_PASS at this address.
        warnOnce('region of a render target that was never rendered');
        encoder.beginRenderPass({ colorAttachments: [{ view: entry.view, loadOp: 'clear', storeOp: 'store',
          clearValue: [0, 0, 0, opaque ? 1 : 0] }] }).end();
        break;
      }
      source.batch = batchId;
      ensureResolved(encoder, source);
      if (rescale || (opaque && !componentSwizzle))
        blitRegion(encoder, sampled(source), entry, x * scale, y * scale, width * scale, height * scale);
      else if (cw > 0 && ch > 0)
        encoder.copyTextureToTexture({ texture: sampled(source).texture, origin: { x: x * scale, y: y * scale } },
          { texture: entry.texture }, [cw, ch]);
      break;
    }
    case 4: // END_PASS
      pass.end(); pass = null;
      break;
    case 7: { // WRITE_TEXELS: address, x, y, width, height, data offset, mask offset
      // Guest texels of a rendered target that a transfer wrote, in the
      // target's texel format, row by row; the mask (one byte per texel,
      // 0xffffffff = none) selects the texels to replace.
      const address = words[cursor++], x = words[cursor++], y = words[cursor++], width = words[cursor++], height = words[cursor++];
      const dataOffset = words[cursor++], maskOffset = words[cursor++];
      const written = targets.get(address);
      if (written) {
        written.batch = batchId;
        writeTexels(encoder, written, x, y, width, height, texData, dataOffset, maskOffset);
      }
      break;
    }
    default:
      throw new Error(`unknown GXM scene command ${command}`);
    }
  }
  if (pass) pass.end();
}

export function hasTarget(address) { return targets.has(address); }

// The covered rectangle keeps its fraction of the padded texture. Integrate
// each destination pixel's source footprint, including noninteger scale ratios.
const regionFilter = `
  @group(0) @binding(1) var<uniform> ratio: vec2f;
  fn filtered(p: vec2f, origin: vec2u) -> vec4f {
    let lo = floor(p) * ratio;
    let hi = (floor(p) + 1.0) * ratio;
    let end = min(vec2u(ceil(hi)), textureDimensions(image) - origin);
    var sum = vec4f(0.0);
    for (var y = u32(lo.y); y < end.y; y++) {
      for (var x = u32(lo.x); x < end.x; x++) {
        let q = vec2f(f32(x), f32(y));
        let weight = min(hi, q + 1.0) - max(lo, q);
        sum += textureLoad(image, origin + vec2u(x, y), 0) * weight.x * weight.y;
      }
    }
    return sum / (ratio.x * ratio.y);
  }`;
const regionPipelines = new Map();
function regionPipeline(format, rescale, opaque) {
  const key = `${format}:${rescale}:${opaque}`;
  let pipeline = regionPipelines.get(key);
  if (!pipeline) {
    const module = device.createShaderModule({ code: `
      @group(0) @binding(0) var image: texture_2d<f32>;
      ${rescale ? regionFilter : ''}
      struct Out { @builtin(position) position: vec4f, @location(0) @interpolate(flat) origin: vec2u };
      @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) origin: u32) -> Out {
        let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
        return Out(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0),
          vec2u(origin & 0xffffu, origin >> 16u));
      }
      @fragment fn fs(input: Out) -> @location(0) vec4f {
        return ${rescale ? 'filtered(input.position.xy, input.origin)'
          : 'textureLoad(image, vec2u(input.position.xy) + input.origin, 0)'};
      }` });
    pipeline = compileHelper(regionPipelines, key, module, format, opaque ? 0x7 : 0xf);
  }
  return pipeline;
}
function blitRegion(encoder, source, entry, x, y, width, height) {
  const rescale = width !== entry.width || height !== entry.height;
  const { pipeline } = regionPipeline(entry.format, rescale, entry.opaque);
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: entry.attachment, loadOp: 'clear', storeOp: 'store',
    clearValue: [0, 0, 0, entry.opaque ? 1 : 0] }] });
  if (entry.cw > 0 && entry.ch > 0) {
    let group = source.opaqueGroup;
    if (rescale || !group) {
      const entries = [{ binding: 0, resource: source.view }];
      if (rescale) {
        const uniform = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
        stagingBuffers.push(uniform);
        new Float32Array(uniform.getMappedRange()).set([width / entry.width, height / entry.height]);
        uniform.unmap();
        entries.push({ binding: 1, resource: { buffer: uniform } });
      }
      group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
      if (!rescale) source.opaqueGroup = group;
    }
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.setScissorRect(0, 0, entry.cw, entry.ch);
    pass.draw(3, 1, 0, y * 65536 + x);
  }
  pass.end();
}
async function prepareBlit(format) {
  if (blitPipelines.has(format)) return;
  try {
    const module = device.createShaderModule({ code: `
      @group(0) @binding(0) var image: texture_2d<f32>;
      @group(0) @binding(1) var linearSampler: sampler;
      struct Out { @builtin(position) position: vec4f, @location(0) uv: vec2f };
      @vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
        let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
        return Out(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
      }
      @fragment fn fs(input: Out) -> @location(0) vec4f {
        return vec4f(textureSample(image, linearSampler, input.uv).rgb, 1.0);
      }` });
    const pipeline = await device.createRenderPipelineAsync({ layout: 'auto',
      vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' } });
    blitPipelines.set(format, pipeline);
    blitSampler ??= device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
  } catch (error) {
    gpuQueue.fail(error);
    throw error;
  }
}

function blit(encoder, target, viewTarget, format) {
  const pipeline = blitPipelines.get(format);
  target.blitGroups ??= new Map();
  let group = target.blitGroups.get(format);
  if (!group) {
    group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: target.view }, { binding: 1, resource: blitSampler }] });
    target.blitGroups.set(format, group);
  }
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: viewTarget, loadOp: 'clear', storeOp: 'store' }] });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.draw(3);
  pass.end();
}

// Present the render target at `address`. Returns false when no GPU target
// exists there (the caller then presents guest memory instead), or null when
// busy (the caller waits and retries WITHOUT falling back to stale CPU pixels).
// `onFrame(generation, width, height, pixels|null)` receives every presented
// frame; pixels are read back only every `readbackEvery` frames.
export function presentTarget(address, onFrame, readbackEvery) {
  const target = targets.get(address);
  if (!target) {
    if (gpuQueue.failure) throw gpuQueue.failure;
    flushBatch();
    return false;
  }
  const generation = presentGeneration + 1;
  const needsReadback = readbackEvery > 0 && generation % readbackEvery === 1 % readbackEvery;
  if (!capacityFor('present')) return null;
  // Shown at its render scale: a downscaled surface's double-size render is
  // filtered to it (the linear blit samples each 2x2 block at its center).
  const width = target.width * target.renderScale, height = target.height * target.renderScale;
  let copy, buffer, bytesPerRow;
  try {
    // Canvas blit, optional RGBA conversion and copy share one submission.
    const encoder = canvasContext || needsReadback ? encoderForBatch() : null;
    if (canvasContext) {
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width; canvas.height = height;
      }
      blit(encoder, target, canvasContext.getCurrentTexture().createView(), canvasFormat);
    }
    if (needsReadback) {
      copy = device.createTexture({ size: [width, height], format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      blit(encoder, target, copy.createView(), 'rgba8unorm');
      bytesPerRow = Math.ceil(width * 4 / 256) * 256;
      buffer = device.createBuffer({ size: bytesPerRow * height,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      encoder.copyTextureToBuffer({ texture: copy }, { buffer, bytesPerRow }, [width, height]);
    }
    flushBatch();
  } catch (error) {
    buffer?.destroy(); copy?.destroy();
    gpuQueue.fail(error);
    ++stats.presentFailures;
    throw error;
  }
  presentGeneration = generation;
  ++stats.presents;
  if (!needsReadback && !frameDelivery) {
    onFrame(generation, width, height, null);
    return true;
  }
  const delivery = needsReadback
    ? mapReadback(buffer, copy, mapped => {
      const pixels = new Uint8Array(width * height * 4);
      for (let y = 0; y < height; ++y)
        pixels.set(mapped.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
      onFrame(generation, width, height, pixels);
    }, frameDelivery)
    : frameDelivery.then(() => {
      if (!gpuQueue.failure) onFrame(generation, width, height, null);
    });
  const done = delivery.catch(error => gpuQueue.fail(error)).finally(() => {
    if (frameDelivery === done) frameDelivery = undefined;
  });
  frameDelivery = done;
  return true;
}

// Surface sync (producer: VITA3K_SURFACE_SYNC=1). The target's texels already
// have the guest's texel bytes (see colorFormats), so a scaled target (and a
// downscaled surface's double-size render) is only box-filtered back to its
// guest size, in its own format. `write(mapped, bytesPerRow)` receives the
// rows while the copy is mapped; the producer stores them in the surface's
// memory layout.
const rescalePipelines = new Map();
const readbackBuffers = new Map();    // size -> idle MAP_READ buffer
function rescalePipeline(format, fromScale, toScale) {
  if (fromScale > toScale && fromScale % toScale === 0) {
    fromScale /= toScale;
    toScale = 1;
  }
  const key = `${format}:${fromScale}:${toScale}`;
  let pipeline = rescalePipelines.get(key);
  if (!pipeline) {
    const module = device.createShaderModule({ code: `
      @group(0) @binding(0) var image: texture_2d<f32>;
      @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
        let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
        return vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0);
      }
      @fragment fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
        ${toScale > fromScale && toScale % fromScale === 0
          ? `return textureLoad(image, vec2u(position.xy) / ${toScale / fromScale}u, 0);`
          : `
        let base = (vec2u(position.xy) / ${toScale}u) * ${fromScale}u;
        var sum = vec4f(0.0);
        for (var y = 0u; y < ${fromScale}u; y++) {
          for (var x = 0u; x < ${fromScale}u; x++) { sum += textureLoad(image, base + vec2u(x, y), 0); }
        }
        return sum / ${fromScale * fromScale}.0;`}
      }` });
    pipeline = compileHelper(rescalePipelines, key, module, format);
  }
  return pipeline;
}
export async function readTarget(address, width, height, pixelBytes, write) {
  // This entry already suspends through Asyncify for mapAsync. Acquire before
  // creating resources or issuing any queue work, just like scene/present.
  await waitForCapacity();
  const target = targets.get(address);
  if (!target || target.width !== width || target.height !== height)
    throw new Error(`no ${width}x${height} render target at ${address.toString(16)}`);
  if (texelBytes[target.gpuFormat] !== pixelBytes)
    throw new Error(`${target.gpuFormat} target read back as ${pixelBytes}-byte guest pixels`);
  const rescale = target.scale !== 1 ? rescalePipeline(target.gpuFormat, target.scale, 1) : null;
  if (rescale?.promise) {
    const gen = sessionGen;
    await waitForPipelines([rescale.promise], gen);
    // The idle flush may have taken the last slot while compilation ran.
    await waitForCapacity();
    checkSession(gen);
  }
  const bytesPerRow = Math.ceil(width * pixelBytes / 256) * 256;
  const size = bytesPerRow * height;
  let buffer;
  try {
    const encoder = encoderForBatch();
    let source = target.texture;
    if (target.scale !== 1) {
      target.guestCopy ??= device.createTexture({ size: [width, height], format: target.gpuFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      source = target.guestCopy;
      drawRescale(encoder, rescale.pipeline, target.view, source.createView());
    }
    buffer = readbackBuffers.get(size) ?? device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    readbackBuffers.delete(size);
    encoder.copyTextureToBuffer({ texture: source }, { buffer, bytesPerRow }, [width, height]);
    flushBatch();
  } catch (error) {
    buffer?.destroy();
    gpuQueue.fail(error);
    throw error;
  }
  try {
    await mapReadback(buffer, null, mapped => {
      write(mapped, bytesPerRow);
      buffer.unmap();
      readbackBuffers.set(size, buffer);
    });
  } catch (error) {
    if (!gpuQueue.failure) buffer.destroy();
    throw gpuQueue.failure ?? error;
  }
  ++stats.surfaceSyncs;
}

export function sceneStats() {
  return { ...stats, device: deviceState, ...gpuQueue?.snapshot(),
    lostReason: deviceLostInfo?.reason ?? null,
    targets: targets.size, textures: textures.size, pipelines: pipelines.size };
}
