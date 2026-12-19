// node --experimental-vm-modules browser/tests/gxm_queue_test.mjs
// Deterministic queue/completion tests and the real scene consumer with a
// controllable WebGPU device. No game files, compiler or Wasm build required.
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import vm from 'node:vm';
import { GpuQueue } from '../web/gpu_queue.js';
import { createGXPShaderAdapter } from '../web/gxp_shader_adapter.js';
import { installThreadBridge } from '../web/thread_bridge.js';

const turn = () => new Promise(resolve => setImmediate(resolve));
function fakeQueue() {
  const submissions = [], probes = [], writes = [];
  return {
    submissions, probes, writes,
    submit(commands) { submissions.push(commands); },
    writeBuffer(buffer, offset, data) { writes.push(['buffer', data.slice(), offset, buffer]); },
    writeTexture(target, data) { writes.push(['texture', data.slice(), submissions.length, target.texture]); },
    onSubmittedWorkDone() {
      return new Promise((resolve, reject) => probes.push({ through: submissions.length, resolve, reject }));
    },
    async complete() {
      assert(probes.length, 'a completion probe must be registered');
      probes.shift().resolve();
      await turn();
    },
    async drain() { while (probes.length) await this.complete(); },
  };
}

test('bounded window, exact completion watermark, eager tail probes and ordered retry', async t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const deviceQueue = fakeQueue();
  let clock = 0;
  const queue = new GpuQueue(deviceQueue, { maxInFlight: 2, now: () => clock });
  queue.submit(['A']); queue.submit(['B']);
  assert.equal(deviceQueue.probes.length, 1);
  assert.equal(queue.hasCapacity(), false);
  assert.throws(() => queue.submit(['C']), /capacity/);
  let resumed = false;
  const waiter = queue.waitForCapacity().then(() => { resumed = true; queue.submit(['C']); });
  await turn();
  assert.equal(resumed, false);
  clock = 12;
  await deviceQueue.complete();
  await waiter;
  assert.equal(queue.snapshot().completedSerial, 1, 'first probe covers only A');
  assert.equal(deviceQueue.probes[0].through, 2, 'probe covers B before C is retried');
  assert.deepEqual(deviceQueue.submissions, [['A'], ['B'], ['C']]);
  clock = 20;
  await deviceQueue.complete();
  assert.equal(queue.snapshot().completedSerial, 2);
  assert.equal(deviceQueue.probes[0].through, 3, 'tail advances without another submit');
  clock = 24;
  await deviceQueue.drain();
  const stats = queue.snapshot();
  assert.equal(stats.inFlight, 0);
  assert.equal(stats.peakInFlight, 2);
  assert.equal(stats.queueWaitMs, 12);
  assert.equal(stats.completionAvgMs, 8);
});

test('loss, completion rejection and missing completion release waiters without allowing more work', async t => {
  t.mock.timers.enable({ apis: ['setInterval', 'Date'] });
  for (const kind of ['lost', 'rejected', 'timeout', 'synchronous-error']) {
    const deviceQueue = fakeQueue();
    if (kind === 'synchronous-error') deviceQueue.onSubmittedWorkDone = () => { throw new Error(kind); };
    const queue = new GpuQueue(deviceQueue, { maxInFlight: 1, now: Date.now, timeoutMs: kind === 'timeout' ? 50 : 15000 });
    if (kind === 'synchronous-error') assert.throws(() => queue.submit(['A']), /synchronous-error/);
    else queue.submit(['A']);
    const waiter = assert.rejects(queue.waitForCapacity(), /lost|rejected|progress|synchronous-error/);
    if (kind === 'lost') queue.fail(new Error('lost'));
    if (kind === 'timeout') t.mock.timers.tick(50);
    if (kind === 'rejected') deviceQueue.probes.shift().reject(new Error('rejected'));
    await waiter;
    assert.throws(() => queue.submit(['B']));
    await deviceQueue.drain();
    assert.equal(queue.snapshot().completedSerial, 0, 'late completions cannot revive a failed queue');
  }
});

test('zero explicitly disables capacity limiting, but retains completion accounting', async t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const deviceQueue = fakeQueue();
  const queue = new GpuQueue(deviceQueue, { maxInFlight: 0 });
  for (let i = 0; i < 20; ++i) queue.submit([i]);
  assert.equal(queue.hasCapacity(), true);
  await deviceQueue.drain();
  assert.equal(queue.snapshot().inFlight, 0);
});

function sceneClock() {
  let now = 0;
  const timers = new Set();
  return {
    performance: { now: () => now },
    setTimeout(callback, delay) {
      const timer = { callback, at: now + delay };
      timers.add(timer);
      return timer;
    },
    setInterval(callback, delay) {
      const timer = { callback, at: now + delay, repeat: delay };
      timers.add(timer);
      return timer;
    },
    clearInterval(timer) { timers.delete(timer); },
    clearTimeout(timer) { timers.delete(timer); },
    elapseWithoutTimers(ms) { now += ms; },
    advance(ms) {
      const end = now + ms;
      for (;;) {
        const next = [...timers].sort((a, b) => a.at - b.at)[0];
        if (!next || next.at > end) break;
        timers.delete(next);
        now = next.at;
        if (next.repeat) { next.at += next.repeat; timers.add(next); }
        next.callback();
      }
      now = end;
    },
  };
}

async function sceneFixture({ adapter, limit = 2, maxTextures = 17, bridge = false, transient = false } = {}) {
  const queue = fakeQueue();
  let lose;
  const buffers = [], textures = [];
  const device = {
    queue,
    features: new Set(),
    limits: { maxSampledTexturesPerShaderStage: maxTextures, maxBufferSize: 1 << 28, maxVertexBuffers: 8 },
    lost: new Promise(resolve => { lose = resolve; }),
    addEventListener() {},
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBindGroupLayout: x => x,
    createPipelineLayout: x => x,
    createBindGroup: x => x,
    createSampler: x => x,
    createShaderModule: x => ({ ...x, getCompilationInfo: async () => ({ messages: [] }) }),
    createRenderPipelineAsync: async descriptor => ({ descriptor, getBindGroupLayout: () => ({}) }),
    createRenderPipeline: descriptor => ({ descriptor, getBindGroupLayout: () => ({}) }),
    createBuffer({ size }) {
      const buffer = { bytes: new ArrayBuffer(size), destroyed: false, destroy() { this.destroyed = true; },
        unmap() {}, mapAsync: async () => {}, getMappedRange() { return this.bytes; } };
      buffers.push(buffer);
      return buffer;
    },
    createTexture(descriptor) {
      const texture = { descriptor, destroyed: false, destroy() { this.destroyed = true; },
        createView() { return { texture: this }; } };
      textures.push(texture);
      return texture;
    },
    createCommandEncoder() {
      const commands = [];
      return {
        beginRenderPass(descriptor) {
          const pass = { descriptor,
            setPipeline(pipeline) { this.pipeline = pipeline; },
            drawPipelines: [],
            groups: [], dynamic: [], verticesBound: [], indices: [], draws: [],
            setBindGroup(index, group, offsets) {
              this.group = this.groups[index] = group;
              if (offsets) this.dynamic.push([...offsets]);
            },
            setStencilReference() {},
            setVertexBuffer(...args) { this.verticesBound.push(args); },
            setIndexBuffer(...args) { this.indices.push(args); },
            drawIndexed(...args) { this.drawPipelines.push(this.pipeline); this.draws.push(args); },
            setViewport() {}, setScissorRect(...rect) { this.scissor = rect; },
            draw(count, instances, first, origin) { this.vertices = count; this.origin = origin; }, end() {} };
          commands.push(['pass', pass]);
          return pass;
        },
        copyTextureToTexture(...args) { commands.push(['copy', ...args]); },
        copyTextureToBuffer() { commands.push(['readback']); },
        finish: () => commands,
      };
    },
  };
  const notices = [], logs = [];
  const clock = sceneClock();
  const context = vm.createContext({ URL, ...clock, console, adapter,
    self: { location: { href: 'https://test/worker.js?maxInFlight=' + limit } },
    navigator: { gpu: { requestAdapter: async () => ({ info: {}, features: new Set(),
      limits: device.limits,
      requestDevice: async () => device }),
      getPreferredCanvasFormat: () => 'bgra8unorm' } },
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
    GPUTextureUsage: { TEXTURE_BINDING: 1, COPY_DST: 2, COPY_SRC: 4, RENDER_ATTACHMENT: 8, TRANSIENT_ATTACHMENT: transient ? 16 : 0 },
    GPUBufferUsage: { VERTEX: 1, INDEX: 2, UNIFORM: 4, STORAGE: 8, COPY_DST: 16, MAP_READ: 32 },
    GPUMapMode: { READ: 1 },
    vita3kWebOnGxmDevice: info => notices.push(info),
  });
  const source = await readFile(new URL('../web/gxm_scene.js', import.meta.url), 'utf8');
  const module = new vm.SourceTextModule(source, { context });
  await module.link(async specifier => {
    if (specifier === './gxp_shader_adapter.js')
      return new vm.SourceTextModule(`export async function createGXPShaderAdapter() {
        return adapter ?? { translate: async (gxp, { requireSnapshot }) => gxp.wgsl
          ? requireSnapshot ? { wgsl: 'fragColorSnapshot' } : gxp
          : { wgsl: typeof gxp === 'string' ? gxp : 'fixture' } };
      }`, { context });
    assert.equal(specifier, './gpu_queue.js');
    return new vm.SourceTextModule(await readFile(new URL('../web/gpu_queue.js', import.meta.url), 'utf8'), { context });
  });
  await module.evaluate();
  if (bridge) {
    const url = new URL('../web/thread_bridge.js', import.meta.url);
    context.setInterval = () => {};
    const coordinator = new vm.SourceTextModule(await readFile(url, 'utf8'), {
      context, initializeImportMeta(meta) { meta.url = url.href; },
      importModuleDynamically(specifier) {
        assert.equal(specifier, './gxm_scene.js');
        return module;
      },
    });
    await coordinator.link(() => {});
    await coordinator.evaluate();
    return { install: coordinator.namespace.installThreadBridge, lose };
  }
  const scene = module.namespace;
  await assert.rejects(scene.init({}), /rebuild vita3k_web_dist/, 'stale Wasm must fail before drawing');
  await assert.rejects(scene.init({ submissionProtocol: 1 }), /rebuild vita3k_web_dist/);
  await scene.init({ submissionProtocol: 2, logger: m => logs.push(m) });
  queue.writes.length = 0;
  let canvasAcquisitions = 0;
  await scene.attachCanvas({ width: 1, height: 1, getContext: () => ({ configure() {},
    getCurrentTexture() { ++canvasAcquisitions; return device.createTexture({ canvas: true }); } }) });
  // Typed arrays must belong to the consumer's realm (as they do in a Worker).
  function commands(...words) {
    context.fixtureWords = [0x32535847, ...words];
    return vm.runInContext('new Uint32Array(fixtureWords)', context);
  }
  function stream(address, textureId) {
    return commands(3, textureId, 1, 1, 1, 0, 4, ...colorPass(address));
  }
  return { scene, clock, device, queue, notices, logs, buffers, textures, lose, stream, commands, context, canvasAcquisitions: () => canvasAcquisitions,
    bytes: vm.runInContext('new Uint8Array([10, 20, 30, 255])', context) };
}

function pendingMaps(device) {
  const maps = [];
  const create = device.createBuffer;
  device.createBuffer = descriptor => {
    const buffer = create(descriptor);
    buffer.mapAsync = () => new Promise(resolve => maps.push(resolve));
    return buffer;
  };
  return maps;
}

const empty = new Uint8Array();
async function submitPrepared(scene, words, data, tex) {
  await scene.prepareScenePipelines(words);
  return scene.trySubmitScene(words, data, tex, true);
}

function colorPass(address, scale = 1, renderScale = 1, snapshot = 0) {
  return [1, address, 0, 1, 1, 0, 0, 0, 0, 0x3f800000, 0, 0, 0, snapshot, scale, renderScale, 4];
}

test('only an unmasked whole-target texel replacement can discard prior color', async () => {
  const { scene, queue, commands, context } = await sceneFixture();
  const address = 0x1000, pass = colorPass(address);
  pass[3] = 2;
  const data = vm.runInContext('new Uint8Array(16)', context);
  assert(await submitPrepared(scene, commands(...pass,
    7, address, 0, 0, 2, 1, 0, 0xffffffff,
    7, address, 0, 0, 2, 1, 0, 8,
    7, address, 1, 0, 1, 1, 0, 0xffffffff), empty, data));
  assert(scene.presentTarget(address, () => {}, 0));
  await queue.drain();
  const ops = queue.submissions[0][0].filter(([kind]) => kind === 'pass')
    .map(([, p]) => p.descriptor.colorAttachments[0].loadOp);
  assert.deepEqual(ops.slice(1, 4), ['clear', 'load', 'load']);
});

test('a late async helper rejection leaves the synchronous pipeline ready for preflight', async t => {
  const { scene, device, queue, commands, bytes } = await sceneFixture();
  const compile = Promise.withResolvers();
  device.createRenderPipelineAsync = () => compile.promise;
  const rejected = t.mock.fn();
  process.on('unhandledRejection', rejected);
  t.after(() => process.off('unhandledRejection', rejected));

  const address = 0x1000;
  const words = commands(...colorPass(address), 7, address, 0, 0, 1, 1, 0, 0xffffffff);
  assert(scene.trySubmitScene(words, empty, bytes));
  assert.equal(scene.prepareScenePipelines(words), null);
  compile.reject(new Error('late helper rejection'));
  await turn();
  assert.equal(rejected.mock.callCount(), 0);
  assert.equal(scene.prepareScenePipelines(words), null);
  assert(scene.trySubmitScene(words, empty, bytes, true));
  await scene.terminate();
  await queue.drain();
  assert.equal(queue.submissions.length, 2);
});

test('transfers, regions, target changes, resolves and scaled readback only compile asynchronously', async () => {
  const { scene, device, queue, commands, bytes } = await sceneFixture();
  device.createRenderPipeline = () => assert.fail('synchronous helper pipeline');
  device.limits.maxTextureDimension2D = 8;
  const address = 0x1000;
  const words = commands(...colorPass(address, 2, 2), ...colorPass(address, 4, 2),
    7, address, 0, 0, 1, 1, 0, 0xffffffff,
    6, 5, address, 0, 0, 5, 1,
    8, 6, address, 0, 0, 1, 1);
  const pending = scene.prepareScenePipelines(words);
  assert(pending);
  assert.equal(queue.writes.length, 0);
  await pending;
  assert(scene.trySubmitScene(words, empty, bytes, true));
  let wrote = false;
  await scene.readTarget(address, 1, 1, 4, () => { wrote = true; });
  assert(wrote);
  const passes = queue.submissions.flat(2).filter(([kind, pass]) => kind === 'pass' && pass.pipeline);
  assert.equal(passes.length, 6);
  await queue.drain();
});

test('scale changes preserve the loaded color target and keep encoder inputs alive until submit', async () => {
  const { scene, queue, commands, bytes } = await sceneFixture();
  const address = 0x1000;
  const submit = queue.submit;
  queue.submit = batches => {
    for (const [kind, unsubmitted] of batches[0]) {
      if (kind === 'pass') assert(!unsubmitted.descriptor.colorAttachments[0].view.texture.destroyed);
      else if (kind === 'copy') assert(!unsubmitted.texture.destroyed);
    }
    submit(batches);
  };
  const words = commands(...colorPass(address, 2), ...colorPass(address), ...colorPass(address, 2), ...colorPass(address, 2, 2));
  assert(await submitPrepared(scene, words, empty, bytes));
  scene.presentTarget(address, () => {}, 0);
  await queue.drain();
  const batch = queue.submissions[0][0].slice(0, -1);
  assert.deepEqual(batch.map(c => c[0]), ['pass', 'pass', 'pass', 'pass', 'pass', 'copy', 'pass']);
  const attachment = i => batch[i][1].descriptor.colorAttachments[0];
  for (const i of [1, 3]) {
    const pass = batch[i][1];
    assert.equal(pass.group.entries[0].resource, attachment(i - 1).view);
    assert.equal(pass.vertices, 3);
    assert.equal(attachment(i).view, attachment(i + 1).view);
    assert.equal(attachment(i + 1).loadOp, 'load');
    assert(attachment(i - 1).view.texture.destroyed);
  }
  assert.match(batch[1][1].pipeline.descriptor.fragment.module.code, /return sum \/ 4\.0/);
  assert.match(batch[3][1].pipeline.descriptor.fragment.module.code, /vec2u\(position\.xy\) \/ 2u/);
  assert.equal(batch[5][1].texture, attachment(4).view.texture);
  assert.equal(batch[5][2].texture, attachment(6).view.texture);
  assert(attachment(4).view.texture.destroyed);
  assert.equal(attachment(6).loadOp, 'load');
  assert(!attachment(6).view.texture.destroyed);
});

test('scale 2 to 4 replicates each of the four render texels', async () => {
  const { scene, queue, commands, bytes } = await sceneFixture();
  assert(await submitPrepared(scene, commands(...colorPass(0x1000, 2, 2), ...colorPass(0x1000, 4, 4)), empty, bytes));
  scene.presentTarget(0x1000, () => {}, 0);
  await queue.drain();
  const code = queue.submissions[0][0][1][1].pipeline.descriptor.fragment.module.code;
  assert(code.includes('return textureLoad(image, vec2u(position.xy) / 2u, 0);'));
});

for (const [from, to] of [[4, 3], [3, 4]]) {
  test(`scale ${from} to ${to} averages all source RGBA samples per guest texel`, async () => {
    const { scene, queue, commands, bytes } = await sceneFixture();
    assert(await submitPrepared(scene, commands(...colorPass(0x1000, from, from), ...colorPass(0x1000, to, to)), empty, bytes));
    scene.presentTarget(0x1000, () => {}, 0);
    await queue.drain();
    const batch = queue.submissions[0][0];
    const code = batch[1][1].pipeline.descriptor.fragment.module.code;
    assert(code.includes(`let base = (vec2u(position.xy) / ${to}u) * ${from}u;`));
    for (const axis of ['x', 'y'])
      assert(code.includes(`for (var ${axis} = 0u; ${axis} < ${from}u; ${axis}++)`));
    assert(code.includes('sum += textureLoad(image, base + vec2u(x, y), 0);'));
    assert(code.includes(`return sum / ${from * from}.0;`));
  });
}

for (const stage of ['encode', 'finish', 'submit']) {
  test(`failed ${stage} releases replaced regions, retired targets and WRITE_TEXELS resources`, async () => {
    const { scene, device, queue, textures, buffers, commands, bytes } = await sceneFixture();
    const address = 0x1000;
    const start = textures.length;
    const words = commands(...colorPass(address, 2, 1, 1),
      6, 1, address, 0, 0, 1, 1,
      6, 1, address, 0, 0, 2, 1,
      7, address, 0, 0, 1, 1, 0, 0,
      ...colorPass(address), ...(stage === 'encode' ? [99] : []));
    await scene.prepareScenePipelines(stage === 'encode' ? words.subarray(0, -1) : words);
    const fail = () => { throw new Error(stage); };
    if (stage === 'finish') {
      const create = device.createCommandEncoder;
      device.createCommandEncoder = () => ({ ...create(), finish: fail });
    }
    if (stage === 'submit') queue.submit = fail;
    assert.throws(() => {
      scene.trySubmitScene(words, empty, bytes, true);
      scene.presentTarget(address, () => {}, 0);
    }, stage === 'encode' ? /unknown GXM scene command 99/ : { message: stage });
    const [target, resolved, snapshot, region, replacement, texels, mask, current] = textures.slice(start);
    for (const texture of [target, resolved, snapshot, region, texels, mask]) assert(texture.destroyed);
    assert(replacement.destroyed && current.destroyed);
    assert.equal(buffers.at(-1).bytes.byteLength, 16);
    assert(buffers.at(-1).destroyed);
    assert.equal(scene.sceneStats().submitSerial, 0);
    assert.throws(() => scene.hasCapacityForScene());
    assert.equal(scene.sceneStats().device, 'error');
  });
}

test('shader cache keys identify the compiler instantiated by the loader', { timeout: 10000 }, async t => {
  const loader = new URL('../../build/pages/shaders/gxp_compiler.mjs', import.meta.url);
  const empty = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0);
  const built = existsSync(loader);
  const binary = built ? await readFile(new URL('gxp_compiler.wasm', loader)) : empty;
  const compilerURL = built ? loader.href :
    'data:text/javascript,export default o => new Promise(resolve => o.instantiateWasm({}, () => resolve({ _gxp_compile_snapshot() {}, _gxp_output_blend_state() { return 0; } })))%0A//compiler.mjs';
  const load = () => createGXPShaderAdapter({ compilerURL, nagaURL: 'naga', wasiShimURL: 'data:text/javascript,export {}' });
  let fetched = Uint8Array.of(1), naga = fetched;
  t.mock.method(globalThis, 'fetch', async url => new Response(url === 'naga' ? naga : fetched));
  await assert.rejects(load(), { name: 'CompileError', message: 'Invalid Naga Wasm module' });
  naga = empty;
  // The built loader can still find a valid adjacent .wasm if it ignores our bytes.
  await assert.rejects(load(), WebAssembly.CompileError);
  // Valid Wasm importing a function from an absent module. The loader's
  // receiveInstance callback cannot report this failure.
  fetched = Uint8Array.of(...empty, 1, 4, 1, 96, 0, 0, 2, 7, 1, 1, 109, 1, 102, 0, 0);
  await assert.rejects(load(), /import/i);

  const keys = [];
  function success(result) {
    const request = { result };
    queueMicrotask(() => request.onsuccess());
    return request;
  }
  const store = { get(key) {
    keys.push(key[0]);
    return success({ spirv: Uint8Array.of(1), wgsl: 'cached', blendState: 1 });
  } };
  const db = { transaction: () => ({ objectStore: () => store }), close() {} };
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'indexedDB', previous);
    else delete globalThis.indexedDB;
  });
  globalThis.indexedDB = { open: () => success(db) };
  // An extra custom section changes the compiler bytes without changing its ABI.
  for (const bytes of [binary, binary, Buffer.concat([binary, Uint8Array.of(0, 2, 1, 65)])]) {
    fetched = bytes;
    const adapter = await load();
    for (const invalid of ['a', 'G'.repeat(64), {}, null])
      assert.equal(await adapter.readCachedShader(invalid), null);
    assert.equal((await adapter.translate(new Uint8Array(156))).wgsl, 'cached');
  }
  assert.equal(keys.length, 3);
  assert.match(keys[0], /^v2:/);
  assert.equal(keys[0], keys[1]);
  assert.notEqual(keys[0], keys[2]);
});

test('invalid WGSL rejects registration and leaves the program id available for retry', async () => {
  const { scene, device, bytes } = await sceneFixture();
  device.createShaderModule = () => ({
    getCompilationInfo: async () => ({ messages: [{ type: 'error', message: 'invalid shader' }] }),
  });
  for (let attempt = 0; attempt < 2; ++attempt)
    await assert.rejects(scene.registerProgram(1, bytes, false), /GXP 1 WGSL: invalid shader/);
  device.createShaderModule = () => ({ getCompilationInfo: async () => ({ messages: [] }) });
  await scene.registerProgram(1, bytes, false);
});

function bridgeFixture(t, gxm, install = installThreadBridge) {
  t.mock.method(globalThis, 'setInterval', () => {});
  const memory = new SharedArrayBuffer(2048);
  const fields = new Uint32Array(memory);
  fields[0] = 0x12345678;
  const module = {
    vita3kGxm: { prepareScenePipelines: () => null, supportsSharedUploads: () => true, hasCapacityForScene: () => true, ...gxm },
    vita3kHostBytes: (offset, length) => new Uint8Array(memory, offset, length),
    vita3kHostOffset: offset => offset,
  };
  install(module, () => {});
  return { call: module.vita3kThreadCall, fields, module };
}

test('coordinator rejects version skew at initialization before any payload access', async t => {
  const { call, module } = bridgeFixture(t, {});
  module.vita3kHostBytes = () => assert.fail('unexpected pointer access');
  await assert.rejects(call('gxm-init-v2', [1]), /Renderer\/runtime mismatch/);
  module.vita3kNullGpu = true;
  await assert.rejects(call('gxm-ring-v2', [64, 128, 16]), /unknown coordinator operation: gxm-ring-v2$/);
  await assert.rejects(call('gxm-ring', [64, 128, 8]), /invalid GXM ring size/);
  assert.equal(await call('gxm-init-v2', [2]), 0);
  await assert.rejects(call('gxm-init', []), /unknown coordinator operation: gxm-init$/);
  assert.equal(await call('gxm-init-v2', [2]), 0);
  await assert.rejects(call('gxm-submit', [4, 1, 8, 4, 24, 4]), /unknown coordinator operation: gxm-submit$/);
});

async function ringFixture(t, gxm, start = 0) {
  const { call, module, fields } = bridgeFixture(t, gxm);
  const header = new Int32Array(fields.buffer, 64, 8);
  const descriptors = new BigUint64Array(fields.buffer, 128, 16 * 6);
  header[0] = start;
  const register = () => call('gxm-ring', [64, 128, 16, 17]);
  await register();
  function push(value) {
    const index = header[0] & 15, offset = 1024 + index * 12;
    fields.set([value, value + 1, value + 2], offset / 4);
    descriptors.set([offset, 1, offset + 4, 4, offset + 8, 4].map(BigInt), index * 6);
    Atomics.add(header, 0, 1);
    Atomics.store(header, 2, 1);
  }
  function barrier(operation, args, reserved = false) {
    if (!reserved) Atomics.add(header, 7, 1);
    args[7] = 17;
    return call(operation, args);
  }
  return { call, barrier, header, register, push, drain: module.vita3kGxmDrainRing, module };
}

test('ring preserves a burst across wrap, capacity retry and a concurrent append', async t => {
  const records = [];
  let resume;
  const { push, header, drain } = await ringFixture(t, {
    supportsSharedUploads: () => false,
    trySubmitScene(words, buf, tex) {
      assert(buf.buffer instanceof ArrayBuffer && tex.buffer instanceof ArrayBuffer);
      records.push([words[0], buf[0], tex[0]]);
      return records.length !== 1;
    },
    waitForCapacity: () => new Promise(resolve => { resume = resolve; }),
  }, 0xfffffff8);
  for (let i = 0; i < 15; ++i) push(i);
  header[3] = 1;
  const waiter = Atomics.waitAsync(header, 3, 1);
  const pending = drain();
  await turn();
  assert.equal(header[1], -8);
  assert.equal(header[3], 1);
  push(15);
  resume();
  await pending;
  assert.equal(await waiter.value, 'ok');
  assert.deepEqual(records, [[0, 1, 2], ...Array.from({ length: 16 }, (_, i) => [i, i + 1, i + 2])]);
  assert.deepEqual([...header.slice(0, 5)], [8, 8, 0, 0, 0]);
});

for (const rejectSecond of [false, true]) {
  test(`active ring drain yields to queued present before scene 2 (reject=${rejectSecond})`, async t => {
    const log = [];
    let release, ready = false;
    const { push, barrier, header, drain } = await ringFixture(t, {
      hasCapacityForScene: () => ready,
      waitForCapacity: () => new Promise(resolve => { release = resolve; }),
      trySubmitScene(words) {
        log.push(words[0]);
        if (rejectSecond && words[0] === 2) throw new Error('scene 2 rejected');
        return true;
      },
      presentTarget() { log.push('present'); return true; },
    });
    push(1);
    const pending = drain();
    await turn();
    // The display thread has taken its snapshot, but the proxy is still in transit.
    Atomics.add(header, 7, 1);
    const sequence = Atomics.load(header, 0);
    push(2);
    ready = true;
    release();
    await pending;
    assert.deepEqual(log, [1]);
    assert.equal(header[2], 0);
    assert.equal(await barrier('gxm-present', [1, 0, sequence], true), 1);
    await turn();
    assert.equal(header[7], 0);
    assert.deepEqual(log, [1, 'present', 2]);
    assert.deepEqual([...header.slice(0, 5)], rejectSecond ? [2, 1, 1, 0, 1] : [2, 2, 0, 0, 0]);
  });
}

test('only the final pending barrier resumes a parked drain', async t => {
  const log = [];
  const { push, barrier, header, drain } = await ringFixture(t, {
    trySubmitScene(words) { log.push(words[0]); return true; },
    presentTarget(id) { log.push('present' + id); return true; },
  });
  Atomics.add(header, 7, 2);
  push(1);
  await drain();
  assert.equal(header[2], 0);
  await barrier('gxm-present', [1, 0, 0], true);
  await turn();
  assert.deepEqual(log, ['present1']);
  await barrier('gxm-present', [2, 0, 0], true);
  await turn();
  assert.deepEqual(log, ['present1', 'present2', 1]);
  assert.equal(header[7], 0);
});

test('FIFO barriers present scene 1 before a concurrent read of scene 2', async t => {
  const log = [];
  let release;
  const { push, barrier, header } = await ringFixture(t, {
    trySubmitScene(words) { log.push(words[0]); return true; },
    presentTarget() {
      if (!release) return null;
      log.push('present');
      return true;
    },
    waitForCapacity: () => new Promise(resolve => { release = resolve; }),
    readTarget() { log.push('read'); },
  });
  push(1);
  const present = barrier('gxm-present', [1, 0, header[0]]);
  push(2);
  const read = barrier('gxm-read', [1, 12, 1, 1, 4, header[0]]);
  await turn();
  assert.deepEqual(log, [1]);
  assert.equal(header[7], 2);
  release();
  assert.deepEqual(await Promise.all([present, read]), [1, 0]);
  assert.deepEqual(log, [1, 'present', 2, 'read']);
  assert.equal(header[7], 0);
});

test('delayed barriers leave the restarted session live and its reservations intact', async t => {
  const { call, barrier, header, module } = await ringFixture(t, { presentTarget: () => true });
  const failures = [];
  module._vita3k_web_gxm_async_fail = gen => failures.push(gen);
  module.vita3kNullGpu = true;
  await call('gxm-init-v2', [2]);
  await call('gxm-ring', [64, 128, 16, 19]);
  Atomics.add(header, 7, 1);
  for (const op of ['gxm-present', 'gxm-read', 'gxm-capacity', 'frame', 'gxm-terminate'])
    assert.equal(await barrier(op, [1, 0, 0], true), -2);
  assert.equal(header[7], 1);
  assert.equal(header[4], 0);
  assert.deepEqual(failures, []);
  assert.equal(await call('gxm-present', [1, 0, 0, 0, 0, 0, 0, 19]), 1);
  assert.equal(header[7], 0);
});

test('device loss after init fails ring registration and wakes the producer', async t => {
  const { install, lose } = await sceneFixture({ bridge: true });
  const { call, fields, module } = bridgeFixture(t, {}, install);
  const failures = [];
  module._vita3k_web_gxm_async_fail = gen => failures.push(gen);
  await call('gxm-init-v2', [2]);
  lose({ reason: 'unknown', message: 'lost before registration' });
  await turn();
  const header = new Int32Array(fields.buffer, 64, 8);
  header[3] = 1;
  const waiter = Atomics.waitAsync(header, 3, 1);
  await assert.rejects(call('gxm-ring', [64, 128, 16, 19]), /lost before registration/);
  assert.deepEqual([...header.slice(3, 5)], [0, 1]);
  assert.equal(await waiter.value, 'ok');
  assert.deepEqual(failures, [19]);
});

test('each causal barrier consumes exactly its prefix, including CPU frames', async t => {
  const log = [];
  const { push, call, barrier, header } = await ringFixture(t, {
    trySubmitScene(words) { log.push(words[0]); return true; },
    presentTarget() { log.push('present'); return true; },
    readTarget() { log.push('read'); },
    terminate() { log.push('terminate'); },
    waitForCapacity() { log.push('capacity'); },
    registerProgram() { throw new Error('recoverable'); },
  });
  globalThis.vita3kWebOnFrame = () => log.push('frame');
  t.after(() => { delete globalThis.vita3kWebOnFrame; });
  for (let n = 1; n <= 5; ++n) push(n);
  await assert.rejects(call('gxm-program', [1, 4, 4, 0]), /recoverable/);
  assert.equal(header[1], 0);
  await barrier('gxm-present', [1, 0, 1]);
  await barrier('gxm-read', [1, 12, 1, 1, 4, 2]);
  await barrier('gxm-capacity', [3]);
  await barrier('frame', [1, 1, 1, 4, 4]);
  await barrier('gxm-terminate', [5]);
  assert.deepEqual(log, [1, 'present', 2, 'read', 3, 'capacity', 4, 'frame', 5, 'terminate']);
});

test('async scene failure wakes the producer, poisons barriers and resets on restart', async t => {
  const { push, call, barrier, header, register, drain, module } = await ringFixture(t, {
    trySubmitScene() { return false; },
    async waitForCapacity() { throw new Error('device lost'); },
  });
  const failures = [];
  module._vita3k_web_gxm_async_fail = gen => failures.push(gen);
  push(1);
  header[3] = 1;
  const waiter = Atomics.waitAsync(header, 3, 1);
  await assert.rejects(drain(), /device lost/);
  assert.equal(await waiter.value, 'ok');
  assert.deepEqual([...header.slice(1, 5)], [0, 1, 0, 1]);
  await assert.rejects(barrier('gxm-present', [1, 0, 1]), /device lost/);
  assert.deepEqual(failures, [17]);
  assert.equal(header[7], 0);
  module.vita3kNullGpu = true;
  await call('gxm-init-v2', [2]);
  await register();
  await drain();
  assert.deepEqual([...header.slice(0, 5)], [1, 1, 0, 0, 0]);
});

test('rejected scene prevents already queued GPU work and guest writes until init', async t => {
  const calls = [];
  let rejectWait;
  const wait = new Promise((_, reject) => { rejectWait = reject; });
  const { call, fields, module } = bridgeFixture(t, {
    hasCapacityForScene() { calls.push('capacity'); return calls.length > 1; },
    waitForCapacity() { calls.push('wait'); return wait; },
    trySubmitScene() { calls.push('submit'); return true; },
    readTarget(address, width, height, size, write) { calls.push('read'); write(new Uint8Array(4).fill(1), 4); },
    presentTarget() { calls.push('present'); return true; },
  });
  const submit = () => call('gxm-submit-v2', [4, 1, 8, 4, 24, 4]);
  const pending = [submit(), submit(), call('gxm-read', [1, 12, 1, 1, 4]), call('gxm-present', [1]), call('gxm-capacity', [])];
  const results = Promise.allSettled(pending);
  await turn();
  const error = new Error('device lost');
  rejectWait(error);
  for (const result of await results) assert.deepEqual(result, { status: 'rejected', reason: error });
  assert.deepEqual(calls, ['capacity', 'wait']);
  assert.equal(fields[3], 0);
  module.vita3kNullGpu = true;
  await call('gxm-init-v2', []);
  assert.equal(await submit(), 0);
});

test('shader translation errors do not poison later scene submissions', async t => {
  let submitted = false;
  const { call } = bridgeFixture(t, {
    async registerProgram() { throw new Error('bad shader'); },
    trySubmitScene() { submitted = true; return true; },
  });
  const program = assert.rejects(call('gxm-program', [1, 4, 4, 0]), /bad shader/);
  assert.equal(await call('gxm-submit-v2', [4, 1, 8, 4, 24, 4]), 0);
  await program;
  assert(submitted);
});

for (const operation of ['gxm-read', 'gxm-present', 'gxm-capacity']) {
  test(`${operation} failure stops queued scenes`, async t => {
    const fail = () => { throw new Error(operation); };
    let submitted = false;
    const { call } = bridgeFixture(t, {
      readTarget: fail, presentTarget: fail, waitForCapacity: fail,
      trySubmitScene() { submitted = true; return true; },
    });
    await Promise.all([
      assert.rejects(call(operation, [1, 12, 1, 1, 4]), { message: operation }),
      assert.rejects(call('gxm-submit-v2', [4, 1, 8, 4, 24, 4]), { message: operation }),
    ]);
    assert(!submitted);
  });
}

test('orderly termination drains accepted frames in order before the next presentation', async t => {
  const { scene, commands, queue, device, buffers } = await sceneFixture({ limit: 4 });
  const { call } = bridgeFixture(t, scene);
  const frames = [], maps = pendingMaps(device);
  assert(scene.trySubmitScene(commands(...colorPass(0x1000)), empty, empty));
  const frame = (generation, width, height, pixels) => {
    assert(scene.hasTarget(0x1000));
    frames.push([generation, pixels?.length]);
  };
  for (const every of [1, 0, 1]) assert(scene.presentTarget(0x1000, frame, every));
  const terminate = call('gxm-terminate', []).then(() => frames.push('terminated'));
  const present = call('gxm-present', [0x1000]);
  globalThis.vita3kWebOnFrame = () => frames.push('cpu');
  t.after(() => { delete globalThis.vita3kWebOnFrame; });
  const cpu = call('frame', [4, 1, 1, 8]);
  maps[1]();
  await turn();
  assert.deepEqual(frames, []);
  assert(!buffers.at(-2).destroyed);
  maps[0]();
  assert.equal(await present, 0);
  await Promise.all([terminate, cpu]);
  assert.deepEqual(frames, [[1, 4], [2, undefined], [3, 4], 'terminated', 'cpu']);
  assert(buffers.slice(-2).every(b => b.destroyed));
  await queue.drain();
});

test('continuous zero-payload passes flush every 32 scenes and retry at capacity', async () => {
  const { scene, queue, commands } = await sceneFixture();
  const pass = commands(...colorPass(0x1000));
  for (let i = 0; i < 160; ++i) {
    if (!scene.trySubmitScene(pass, empty, empty)) {
      assert.equal(scene.sceneStats().inFlight, 2);
      await queue.complete();
      assert(scene.trySubmitScene(pass, empty, empty));
    }
    assert.equal(queue.submissions.length, Math.floor(i / 32));
  }
  await scene.terminate();
  await queue.drain();
  assert.deepEqual(queue.submissions.map(([batch]) => batch.length), [32, 32, 32, 32, 32]);
  assert.equal(scene.sceneStats().peakInFlight, 2);
  assert.equal(scene.sceneStats().scenes, 160);
});

for (const operation of ['gxm-submit-v2', 'gxm-present']) {
  test(`${operation} records time spent waiting for rejected capacity`, async t => {
    let now = 0;
    t.mock.method(performance, 'now', () => now);
    const { call, fields } = bridgeFixture(t, {
      hasCapacityForScene: () => false,
      presentTarget: () => null,
      async waitForCapacity() { now += 2.5; throw new Error('device lost'); },
    });
    fields.fill(0xffffffff, 3);
    const submit = operation === 'gxm-submit-v2';
    await assert.rejects(call(operation, submit ? [4, 1, 8, 4, 24, 4, 12, 16] : [1, 12]), /device lost/);
    assert.equal(fields[3], 2500);
    if (submit) assert.equal(fields[4], 0);
  });
}

test('coordinator timing separates retries from acceptance and ignores absent out-pointers', async t => {
  let now = 0, waits = 0;
  t.mock.method(performance, 'now', () => now);
  const { call, fields } = bridgeFixture(t, {
    prepareScenePipelines: () => Promise.resolve().then(() => { now += 7; }),
    hasCapacityForScene: () => waits !== 2,
    trySubmitScene(words, data, tex) {
      assert.equal(words.buffer, fields.buffer);
      assert.equal(data.buffer, fields.buffer);
      assert.equal(tex.buffer, fields.buffer);
      now += 1.25;
      return !waits;
    },
    presentTarget() { now += 4; return waits ? null : true; },
    async waitForCapacity() { --waits; now += 3; },
  });
  for (const retries of [0, 2]) {
    fields.fill(0xffffffff, 3);
    waits = retries;
    assert.equal(await call('gxm-submit-v2', [4, 1, 8, 4, 24, 4, 12, 16]), 0);
    assert.equal(fields[3], 7000 + 3000 * retries);
    assert.equal(fields[4], retries ? 2500 : 1250);
    waits = retries;
    assert.equal(await call('gxm-present', [1, 20]), 1);
    assert.equal(fields[5], 3000 * retries);
  }
  assert.equal(await call('gxm-submit-v2', [4, 1, 8, 4, 24, 4, 0, 0]), 0);
  assert.equal(await call('gxm-present', [1, 0]), 1);
  assert.equal(fields[0], 0x12345678);
});

test('scene and presentation retries preserve every stream/upload, including alternating targets', async () => {
  const f = await sceneFixture();
  const { scene, queue, stream, bytes } = f;
  const A = 0x1000, B = 0x2000;
  assert.equal(scene.trySubmitScene(stream(A, 1), empty, bytes), true);
  assert.equal(scene.trySubmitScene(stream(B, 1), empty, bytes), true);
  const writesBefore = queue.writes.length;
  assert.equal(scene.trySubmitScene(stream(A, 1), empty, bytes), false);
  const frames = [];
  const frame = (...args) => frames.push(args);
  assert.equal(scene.presentTarget(A, frame, 0), null, 'busy is distinct from missing GPU target');
  assert.equal(f.canvasAcquisitions(), 0, 'busy present does not acquire/overwrite canvas');
  assert.equal(frames.length, 0);
  assert.equal(queue.writes.length, writesBefore, 'busy scene does not mutate GPU resources');
  await queue.complete();
  assert.equal(scene.trySubmitScene(stream(A, 1), empty, bytes), true);
  assert.equal(queue.writes.filter(([kind]) => kind === 'texture').length, 3, 'retry uploads the texture exactly once');
  await queue.drain();
  assert.equal(scene.presentTarget(A, frame, 0), true);
  assert.equal(scene.presentTarget(B, frame, 0), true);
  assert.equal(scene.presentTarget(A, frame, 0), null, 'presentation also consumes queue capacity');
  assert.deepEqual(frames.map(f => f[0]), [1, 2], 'busy presents do not increment the FPS/generation');
  await queue.drain();
  assert.equal(scene.presentTarget(A, frame, 0), true);
  await queue.drain();
  const stats = scene.sceneStats();
  assert.equal(stats.scenes, 3);
  assert.equal(stats.presents, 3);
  assert.equal(stats.submitSerial, 5, 'two hazard flushes and three blits');
  assert.equal(stats.peakInFlight, 2);
  assert.equal(stats.droppedScenes, 0);
});

test('canvas + pixel readback share one bounded submission; surface sync waits too', async () => {
  const f = await sceneFixture();
  const { scene, queue, stream, bytes } = f;
  scene.trySubmitScene(stream(0x1000, 1), empty, bytes);
  await queue.drain();
  const frames = [];
  const before = queue.submissions.length;
  assert.equal(scene.presentTarget(0x1000, (...args) => frames.push(args), 1), true);
  assert.equal(queue.submissions.length, before + 1);
  await turn();
  assert.equal(frames[0][3].length, 4);
  assert(f.buffers.at(-1).destroyed, 'presentation readback buffer released');
  assert(f.textures.at(-1).destroyed, 'presentation readback texture released');
  scene.presentTarget(0x1000, () => {}, 0); // window full
  const full = queue.submissions.length;
  let mapped = false;
  const read = scene.readTarget(0x1000, 1, 1, 4, () => { mapped = true; });
  await turn();
  assert.equal(queue.submissions.length, full);
  assert.equal(mapped, false);
  await queue.complete();
  await read;
  assert.equal(queue.submissions.length, full + 1);
  await queue.drain();
  assert.equal(scene.sceneStats().surfaceSyncs, 1);
  assert.equal(scene.sceneStats().peakInFlight, 2);
});

test('device loss unblocks a renderer wait and forbids subsequent uploads', async () => {
  const f = await sceneFixture();
  f.scene.trySubmitScene(f.stream(0x1000, 1), empty, f.bytes);
  f.scene.trySubmitScene(f.stream(0x2000, 2), empty, f.bytes);
  f.scene.presentTarget(0x1000, () => {}, 0);
  f.scene.presentTarget(0x2000, () => {}, 0);
  const wait = assert.rejects(f.scene.waitForCapacity(), /device lost/);
  f.lose({ reason: 'destroyed', message: 'test loss' });
  await wait;
  assert.throws(() => f.scene.trySubmitScene(f.stream(0x1000, 3), empty, f.bytes), /device lost/);
  assert.equal(f.notices.length, 1);
  await f.queue.drain();
});

test('GXS1 cannot enter a GXS2 batch', async () => {
  const { scene, queue } = await sceneFixture();
  assert.throws(() => scene.trySubmitScene(Uint32Array.of(0x31535847), empty, empty), /unknown GXM scene stream/);
  assert.equal(queue.writes.length, 0);
});

test('one frame uses one encoder and submission with disjoint payloads and aligned slots', async () => {
  const { scene, device, stream, bytes, queue } = await sceneFixture();
  const create = device.createCommandEncoder;
  let encoders = 0;
  device.createCommandEncoder = () => { ++encoders; return create(); };
  for (let i = 1; i <= 9; ++i)
    assert(scene.trySubmitScene(stream(0x1000, i), Uint8Array.of(i, 0, 0, 0), bytes));
  assert.equal(queue.submissions.length, 0);
  assert(scene.presentTarget(0x1000, () => {}, 1));
  assert.equal(encoders, 1);
  assert.equal(queue.submissions.length, 1);
  assert.equal(queue.submissions[0][0].filter(c => c[0] === 'pass').length, 11);
  for (let i = 0; i < 9; ++i) {
    const [kind, data, offset, buffer] = queue.writes[i * 2];
    assert.equal(kind, 'buffer');
    assert.deepEqual([...data], [i + 1, 0, 0, 0]);
    assert.equal(offset, i * 256);
    assert.equal(buffer, queue.writes[0][3]);
    assert.deepEqual([...queue.writes[i * 2 + 1][1]], [...bytes]);
  }
  await queue.drain();
});

test('texture rewrite, target resize and region access flush before the next scene', async () => {
  const { scene, stream, commands, queue, bytes } = await sceneFixture();
  const address = 0x1000;
  assert(scene.trySubmitScene(stream(address, 1), empty, bytes));
  assert(scene.trySubmitScene(stream(address, 1), empty, bytes));
  assert.deepEqual(queue.writes.map(w => [w[0], w[2]]), [['texture', 0], ['texture', 1]]);
  assert.equal(queue.writes[0][3], queue.writes[1][3], 'same view survives a content update');
  await queue.drain();
  assert(await submitPrepared(scene, commands(...colorPass(address, 2)), empty, empty));
  assert.equal(queue.submissions.length, 2);
  const region = commands(6, 2, address, 0, 0, 1, 1);
  assert.equal(scene.trySubmitScene(region, empty, empty), false, 'region flush filled the last slot');
  assert.equal(queue.submissions.length, 3);
  await queue.complete();
  assert(scene.trySubmitScene(region, empty, empty));
  await scene.readTarget(address, 1, 1, 4, () => {
    assert.equal(queue.submissions.at(-1)[0].at(-1)[0], 'readback');
  });
  assert.equal(queue.submissions.length, 4);
  await queue.drain();
});

test('ring rollover fills capacity before accepting any incoming bytes, then grows and wraps', async () => {
  const { scene, commands, queue } = await sceneFixture({ limit: 1 });
  const sceneWords = commands(...colorPass(0x1000));
  const full = new Uint8Array(1 << 20), large = new Uint8Array(full.length + 4);
  assert(scene.trySubmitScene(sceneWords, full, empty));
  assert.equal(scene.trySubmitScene(sceneWords, large, empty), false);
  assert.equal(queue.writes.length, 1);
  assert.equal(scene.hasCapacityForScene(), false);
  for (const data of [large, full, full]) {
    const ready = scene.waitForCapacity();
    await queue.complete();
    await ready;
    assert(scene.trySubmitScene(sceneWords, data, empty));
    assert(scene.presentTarget(0x1000, () => {}, 0));
  }
  const slots = queue.writes.map(w => w[3]);
  assert.equal(new Set(slots).size, 3);
  assert.equal(slots[0], slots[3]);
  assert(slots[1].bytes.byteLength >= large.length);
  assert.equal(scene.sceneStats().peakInFlight, 1);
  await queue.drain();
});

test('nine scenes over 40 ms submit once after the last scene goes idle or presents', async () => {
  for (const present of [false, true]) {
    const { scene, clock, queue, commands } = await sceneFixture();
    const words = commands(...colorPass(0x1000));
    for (let i = 0; i < 9; ++i) {
      if (i) clock.advance(5);
      assert(scene.trySubmitScene(words, empty, empty));
    }
    clock.advance(22);
    assert.equal(queue.submissions.length, 0);
    if (present) assert(scene.presentTarget(0x1000, () => {}, 0));
    clock.advance(2);
    assert.equal(queue.submissions.length, 1);
    assert.equal(queue.submissions[0][0].length, present ? 10 : 9);
    await queue.drain();
  }
});

test('a standalone scene submits on idle and device loss cancels a pending encoder', async () => {
  const { scene, clock, queue, commands, bytes, lose, buffers } = await sceneFixture();
  const words = commands(...colorPass(0x1000));
  assert(scene.trySubmitScene(words, bytes, empty));
  clock.advance(24);
  assert.equal(queue.submissions.length, 1);
  await queue.drain();
  assert(scene.trySubmitScene(words, bytes, empty));
  lose({ reason: 'destroyed' });
  await turn();
  clock.advance(24);
  assert(buffers.every(b => b.destroyed));
  assert.equal(queue.submissions.length, 1);
  assert.throws(() => scene.hasCapacityForScene(), /lost/);
});

function draw(indexOffset, id, indexSize = 2, { unit = 15, sampler = [0, 0, 0, 2, 2, 0],
  streams = [[8, 24, 24]], attributes = [[0, 0, 0, 9, 2]], blend = Array(7).fill(0), count = 3, topology = 0 } = {}) {
  return [2, 1, 2, 0, topology, ...blend, ...Array(13).fill(0), 0,
    streams.length, ...streams.flat(), attributes.length, ...attributes.flat(),
    indexSize, count, indexOffset, ...Array(8).fill(0), 256, 512, 768, 16, 1024, 16,
    2, unit, id, ...sampler, 19, 3, 0, 0, 0, 2, 2, 0];
}

test('colliding sampler words keep distinct bindings and consecutive pipelines reset with the session', async () => {
  const { scene, commands, queue, bytes } = await sceneFixture();
  const register = async () => {
    await scene.registerProgram(1, 'vertex', false);
    await scene.registerProgram(2, '@group(3) @binding(28) @group(3) @binding(30)', true);
  };
  await register();
  // Unit 14 generation 2 and unit 15 generation 1. Both keys hash to 583994103.
  const a = [0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 12];
  const b = [0, 1, 1, 3, 2, 2, 1, 1, 0, 0, 2, 3];
  const pass = values => {
    const words = draw(0, 1, 2, { sampler: values.slice(6) });
    words.splice(-8, 8, 14, 2, ...values.slice(0, 6));
    return [...colorPass(0x1000).slice(0, -1), ...words, 4];
  };
  const submit = async (...passes) => {
    assert(scene.trySubmitScene(commands(3, 1, 1, 1, 1, 0, 4, 3, 2, 1, 1, 1, 0, 4,
      ...passes.flatMap(pass)), new Uint8Array(1040), bytes));
    assert(scene.presentTarget(0x1000, () => {}, 0));
    await queue.drain();
    return queue.submissions.at(-1)[0].map(([, p]) => p);
  };
  const [first, collision, repeat] = await submit(a, b, a);
  assert.notEqual(collision.groups[3], first.groups[3]);
  assert.equal(first.groups[3].entries[1].resource.lodMaxClamp, 1);
  assert.equal(collision.groups[3].entries[1].resource.lodMaxClamp, 2);
  assert.equal(repeat.groups[3], first.groups[3]);
  assert.equal(repeat.pipeline, first.pipeline);
  assert.equal(collision.pipeline, first.pipeline);
  await scene.init({ submissionProtocol: 2 });
  await register();
  const [next] = await submit(a);
  assert.notEqual(next.pipeline, first.pipeline);
  assert(first.groups[3].entries[0].resource.texture.destroyed);
  const uploaded = queue.writes.findLast(([kind]) => kind === 'texture')[3];
  assert.equal(next.groups[3].entries[0].resource.texture, uploaded, 'unit 14 binds the second upload of the new session');
});

test('near capacity a texture hit promotes the binding and still orders a rewrite', async () => {
  const { scene, commands, queue, bytes } = await sceneFixture();
  await scene.registerProgram(1, 'vertex', false);
  await scene.registerProgram(2, '@group(3) @binding(30)', true);
  const pass = lod => [...colorPass(0x1000).slice(0, -1), ...draw(0, 1, 2, { sampler: [0, 0, 0, 2, 2, lod] }), 4];
  const upload = [3, 1, 1, 1, 1, 0, 4];
  const data = new Uint8Array(1040);
  for (let start = 0; start < 1024; start += 256) {
    const body = Array.from({ length: 256 }, (_, i) => pass(start + i)).flat();
    assert(scene.trySubmitScene(commands(...(start ? [] : upload), ...body), data, bytes));
  }
  assert(scene.presentTarget(0x1000, () => {}, 0));
  await queue.drain();
  const [first, second] = queue.submissions[0][0];
  assert(scene.trySubmitScene(commands(...pass(0), ...pass(1024), ...pass(0), ...pass(1)), data, bytes));
  assert(scene.presentTarget(0x1000, () => {}, 0));
  await queue.drain();
  const [hot, , repeated, evicted] = queue.submissions[1][0];
  assert.equal(hot[1].groups[3], first[1].groups[3]);
  assert.equal(repeated[1].groups[3], first[1].groups[3]);
  assert.notEqual(evicted[1].groups[3], second[1].groups[3]);

  // A cache miss would also mark texture 1, masking a missing update on a hit.
  assert(scene.trySubmitScene(commands(...pass(0)), data, bytes));
  assert.equal(queue.submissions.length, 2);
  assert(scene.trySubmitScene(commands(...upload), empty, bytes));
  const rewrite = queue.writes.findLast(([kind]) => kind === 'texture');
  assert.equal(rewrite[2], 3, 'a hit alone orders the rewrite after the draw');
  assert.equal(queue.submissions[2][0][0][1].groups[3], first[1].groups[3]);
  await scene.terminate();
  await queue.drain();
});

test('compact GXS2 layouts bind eight converted attributes or one shared direct stream', async () => {
  // guest_gxm_tests.h checks the producer's packed and sparse inputs.
  const { scene, device, commands, queue } = await sceneFixture();
  await scene.registerProgram(1, 'vertex', false);
  await scene.registerProgram(2, 'fragment', true);
  const slots = Array.from({ length: 8 }, (_, i) => i);
  const packed = { streams: slots.map(i => [4, 16 + 12 * i, 12]), attributes: slots.map(i => [i, i, 0, 9, 1]) };
  const sparse = { streams: [[16, 16, 48]], attributes: [[0, 0, 0, 9, 2], [1, 0, 8, 9, 2]] };
  const pass = layout => [...colorPass(0x1000).slice(0, -1), ...draw(0, 0, 2, layout), 4];
  assert(scene.trySubmitScene(commands(...pass(packed), ...pass(sparse)), new Uint8Array(1040), empty));
  assert(scene.presentTarget(0x1000, () => {}, 0));
  await queue.drain();
  for (const [i, expected] of [slots, [0]].entries()) {
    const pass = queue.submissions[0][0][i][1];
    const buffers = pass.pipeline.descriptor.vertex.buffers;
    assert(buffers.length <= device.limits.maxVertexBuffers);
    assert.deepEqual(pass.verticesBound.map(([slot]) => slot), expected);
    assert.deepEqual(Array.from(buffers, b => Array.from(b.attributes, a => a.shaderLocation)),
      i === 0 ? slots.map(slot => [slot]) : [[0, 1]]);
  }
});

for (const opcode of [6, 8]) {
  test(`scaled padded region ${opcode} uses the largest fitting scale and clips coverage`, async () => {
    const { scene, commands, device, queue } = await sceneFixture();
    device.limits.maxTextureDimension2D = 12;
    const pass = colorPass(0x1000, 4, 4);
    pass[3] = 3;
    pass[4] = 2;
    assert(await submitPrepared(scene, commands(...pass,
      opcode, 5, 0x1000, 1, 1, 5, 4,
      opcode, 6, 0x1000, 1, 1, 3, 16), empty, empty));
    await scene.terminate();
    await queue.drain();
    const [, scaled, clamped] = queue.submissions[0][0].map(([, p]) => p);
    for (const [p, size, scissor, ratio] of [
      [scaled, [10, 8], [0, 0, 4, 2], [2, 2]],
      [clamped, [3, 12], [0, 0, 2, 1], [4, Math.fround(16 / 3)]],
    ]) {
      const attachment = p.descriptor.colorAttachments[0];
      assert.deepEqual([...attachment.view.texture.descriptor.size], size);
      assert.deepEqual([...attachment.clearValue], [0, 0, 0, opcode === 8 ? 1 : 0]);
      assert.equal(p.pipeline.descriptor.fragment.targets[0].writeMask, opcode === 8 ? 7 : 15);
      assert.deepEqual(p.scissor, scissor);
      assert.equal(p.origin, 4 * 65536 + 4);
      assert.deepEqual([...new Float32Array(p.group.entries[1].resource.buffer.bytes)], ratio);
    }
  });

  test(`first-pass region ${opcode} clears before sampling, then copies the rendered target`, async () => {
    const { scene, commands, queue, logs } = await sceneFixture();
    await scene.registerProgram(1, 'vertex', false);
    await scene.registerProgram(2, '@group(3) @binding(0)', true);
    const address = 0x1000, data = new Uint8Array(1040);
    const region = [opcode, 5, address, 0, 0, 2, 1];
    const pass = [...colorPass(address).slice(0, -1), ...draw(0, 5, 2, { unit: 0 }), 4];
    assert(await submitPrepared(scene, commands(...region, ...pass), data, empty));
    assert(scene.presentTarget(address, () => {}, 0));
    await queue.drain();
    const [clear, first] = queue.submissions[0][0].map(([, command]) => command);
    const initial = first.groups[3].entries[0].resource;
    assert.deepEqual([...initial.texture.descriptor.size], [2, 1]);
    const attachment = clear.descriptor.colorAttachments[0];
    assert.equal(attachment.view, initial);
    assert.equal(attachment.loadOp, 'clear');
    assert.deepEqual([...attachment.clearValue], [0, 0, 0, opcode === 8 ? 1 : 0]);
    assert(logs.some(m => m.includes('region of a render target that was never rendered')));
    assert(await submitPrepared(scene, commands(...region, ...pass), data, empty));
    assert(scene.presentTarget(address, () => {}, 0));
    await queue.drain();
    const second = queue.submissions[1][0].find(([, p]) => p.draws?.length)[1];
    assert.notEqual(second.groups[3].entries[0].resource, initial);
    assert.equal(scene.sceneStats().draws, 2);
    assert.equal(scene.sceneStats().device, 'active');
  });
}

test('absent units, missing IDs and unrendered aliases share the dummy view and default sampler', async () => {
  const { scene, commands, queue, logs } = await sceneFixture();
  await scene.registerProgram(1, '@group(2) @binding(0)', false);
  await scene.registerProgram(2, '@group(3) @binding(30)', true);
  const a = 0x1000;
  const pass = id => [...colorPass(a).slice(0, -1), ...draw(0, id, 2, { sampler: [1, 1, 1, 0, 0, 4] }), 4];
  assert(scene.trySubmitScene(commands(...pass(7), ...pass(0x80000800), ...pass(0x80000800)), new Uint8Array(1040), empty));
  assert(scene.presentTarget(a, () => {}, 0));
  await queue.drain();
  const [, first] = queue.submissions[0][0][0];
  const [view, sampler] = first.groups[3].entries.map(e => e.resource);
  assert.equal(first.groups[2].entries[0].resource, view);
  assert.equal(queue.submissions[0][0][1][1].groups[3], first.groups[3]);
  assert.deepEqual([...view.texture.descriptor.size], [1, 1]);
  assert.deepEqual({ ...sampler }, { minFilter: 'nearest', magFilter: 'nearest', mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', lodMinClamp: 0, lodMaxClamp: 0 });
  assert.equal(logs.filter(m => m.includes('texture aliases a render target that was never rendered')).length, 1);
  assert.equal(scene.sceneStats().draws, 3);
});

test('MIN and MAX ignore guest ONE/ZERO blend factors independently of ADD', async () => {
  const { scene, commands, queue } = await sceneFixture();
  await scene.registerProgram(1, 'vertex', false);
  await scene.registerProgram(2, 'fragment', true);
  const pass = (color, alpha, src = 1) => {
    const words = draw(0, 1, 2, { blend: [15, color, alpha, src, 0, 1, 0] });
    return [...colorPass(0x1000).slice(0, -1), ...words, 4];
  };
  assert(scene.trySubmitScene(commands(...pass(4, 5), ...pass(1, 4), ...pass(5, 1), ...pass(1, 1, 10)), new Uint8Array(1040), empty));
  assert(scene.presentTarget(0x1000, () => {}, 0));
  await queue.drain();
  const min = { operation: 'min', srcFactor: 'one', dstFactor: 'one' };
  const max = { ...min, operation: 'max' };
  const add = { operation: 'add', srcFactor: 'one', dstFactor: 'zero' };
  const saturated = { ...add, srcFactor: 'src-alpha-saturated' };
  for (const [i, [color, alpha]] of [[min, max], [add, min], [max, add], [saturated, add]].entries()) {
    const blend = queue.submissions[0][0][i][1].pipeline.descriptor.fragment.targets[0].blend;
    assert.deepEqual({ ...blend.color }, color);
    assert.deepEqual({ ...blend.alpha }, alpha);
  }
});

for (const elapsed of [15000, 15500]) {
  test(`queue timeout at ${elapsed} ms cancels mappings and suppresses late writes and frames`, async () => {
    const { scene, commands, buffers, textures, device, clock, queue } = await sceneFixture();
    assert(scene.trySubmitScene(commands(...colorPass(0x1000)), empty, empty));
    const create = device.createBuffer;
    let frames = 0, finishFrame;
    device.createBuffer = descriptor => {
      const buffer = create(descriptor);
      buffer.mapAsync = () => new Promise((resolve, reject) => {
        if (!finishFrame) finishFrame = resolve;
        else {
          const destroy = buffer.destroy.bind(buffer);
          buffer.destroy = () => { destroy(); reject(new Error('mapping cancelled')); };
        }
      });
      return buffer;
    };
    assert(scene.presentTarget(0x1000, () => ++frames, 1));
    const frame = buffers.at(-1), copy = textures.at(-1);
    const read = assert.rejects(scene.readTarget(0x1000, 1, 1, 4, () => assert.fail('late write')), /no observed progress/);
    await turn();
    const surface = buffers.at(-1);
    assert.notEqual(surface, frame);
    const terminating = assert.rejects(scene.terminate(), /no observed progress/);
    clock.advance(14999);
    assert(!frame.destroyed && !surface.destroyed);
    if (elapsed === 15000) clock.advance(1);
    else {
      clock.elapseWithoutTimers(elapsed - 14999);
      await queue.complete();
    }
    assert.equal(scene.sceneStats().completedSerial, 0);
    assert(frame.destroyed && copy.destroyed && surface.destroyed);
    await Promise.all([read, terminating]);
    finishFrame();
    await queue.drain();
    assert.equal(frames, 0);
  });
}

test('terminal failure destroys pooled readbacks and rejects a late mapping without repooling', async () => {
  const { scene, commands, buffers, device, queue } = await sceneFixture();
  const taller = colorPass(0x2000);
  taller[4] = 2;
  assert(scene.trySubmitScene(commands(...colorPass(0x1000), ...taller), empty, empty));
  await scene.readTarget(0x1000, 1, 1, 4, () => {});
  const idle = buffers.at(-1);
  assert(!idle.destroyed);
  let mapped;
  const create = device.createBuffer;
  device.createBuffer = descriptor => {
    const buffer = create(descriptor);
    buffer.mapAsync = () => new Promise(resolve => { mapped = resolve; });
    return buffer;
  };
  const read = assert.rejects(scene.readTarget(0x2000, 1, 2, 4, () => assert.fail('failed read reached guest memory')), /terminal failure/);
  await turn();
  const pending = buffers.at(-1);
  queue.probes.shift().reject(new Error('terminal failure'));
  await turn();
  assert(idle.destroyed && pending.destroyed);
  await read;
  mapped();
  await turn();
});

test('sparse layouts, unit 15, targeted cache invalidation and firstIndex on a nonzero base', async () => {
  const { scene, commands, stream, queue, bytes } = await sceneFixture({ maxTextures: 16 });
  await scene.registerProgram(1, '@group(2) @binding(6) @group(2) @binding(7)', false);
  await scene.registerProgram(2, '@group(3) @binding(30) @group(3) @binding(31)', true);
  const a = 0x1000;
  const pass = (...body) => [...colorPass(a).slice(0, -1), ...body, 4];
  const upload = (id, w = 1) => [3, id, w, 1, 1, 0, w * 4];
  const data = new Uint8Array(1040);
  assert(scene.trySubmitScene(stream(a, 3), bytes, bytes));
  assert(scene.trySubmitScene(commands(...upload(1), ...pass(...draw(0, 1), ...draw(6, 1), ...draw(12, 1, 4))), data, bytes));
  assert(scene.trySubmitScene(commands(...upload(2), ...pass(...draw(0, 1))), data, bytes));
  assert(scene.trySubmitScene(commands(...upload(1, 2), ...pass(...draw(0, 1))), data, new Uint8Array(8)));
  assert.equal(queue.submissions.length, 1);
  const [, [, first], [, unrelated]] = queue.submissions[0][0];
  const layouts = first.pipeline.descriptor.layout.bindGroupLayouts;
  assert.deepEqual(Array.from(layouts, l => l.entries.length), [4, 0, 2, 2]);
  assert.deepEqual(Array.from(first.groups[2].entries, e => e.binding), [6, 7]);
  assert.deepEqual(Array.from(first.groups[3].entries, e => e.binding), [30, 31]);
  assert.equal(first.groups[3], unrelated.groups[3]);
  assert.deepEqual(first.indices.map(b => b.slice(1)), [['uint16'], ['uint32']]);
  assert.deepEqual(first.draws, [[3, 1, 128], [3, 1, 131], [3, 1, 67]]);
  assert.deepEqual(first.dynamic, [[512, 768, 1024, 1280]]);
  assert.equal(first.verticesBound[0][2], 280);
  assert(scene.presentTarget(a, () => {}, 0));
  const replaced = queue.submissions[1][0][0][1];
  assert.notEqual(first.groups[3], replaced.groups[3]);
  assert.equal(first.groups[2], replaced.groups[2]);
  assert.equal(first.pipeline.descriptor.layout, replaced.pipeline.descriptor.layout);
  await queue.drain();
});

test('coordinator stages nonshared payloads separately and reuses both allocations', async t => {
  const seen = [];
  const { call, fields } = bridgeFixture(t, {
    supportsSharedUploads: () => false,
    trySubmitScene(words, buf, tex) {
      assert.equal(words.buffer, fields.buffer);
      assert(buf.buffer instanceof ArrayBuffer && tex.buffer instanceof ArrayBuffer);
      assert.notEqual(buf.buffer, tex.buffer);
      assert.deepEqual([...buf], [1, 0, 0, 0]);
      assert.deepEqual([...tex], [2, 0, 0, 0]);
      seen.push([buf.buffer, tex.buffer]);
      return true;
    },
  });
  fields.set([1, 2], 2);
  for (let n = 0; n < 2; ++n) await call('gxm-submit-v2', [4, 1, 8, 4, 12, 4]);
  for (const i of [0, 1]) assert.equal(seen[0][i], seen[1][i]);
});

test('two versions of one texture inside a scene stay distinct until submit', async () => {
  const { scene, commands, queue, bytes } = await sceneFixture();
  const upload = [3, 5, 1, 1, 1, 0, 4];
  assert(scene.trySubmitScene(commands(...upload, ...colorPass(0x1000), ...upload), empty, bytes));
  const [before, after] = queue.writes.map(w => w[3]);
  assert.notEqual(before, after);
  assert(!before.destroyed);
  assert(scene.presentTarget(0x1000, () => {}, 0));
  assert(before.destroyed && !after.destroyed);
  await queue.drain();
});

for (const failure of ['final flush', 'pending readback']) {
  test(`termination propagates rejected ${failure} and wakes capacity waiters`, async t => {
    const { scene, commands, queue, device, context } = await sceneFixture({ limit: 1 });
    const { call } = bridgeFixture(t, scene);
    assert(scene.trySubmitScene(commands(...colorPass(0x1000)), empty, empty));
    const error = new (vm.runInContext('Error', context))(failure);
    let rejectMap;
    if (failure === 'pending readback') {
      const create = device.createBuffer;
      device.createBuffer = descriptor => {
        const buffer = create(descriptor);
        buffer.mapAsync = () => new Promise((_, reject) => { rejectMap = reject; });
        return buffer;
      };
      assert(scene.presentTarget(0x1000, () => assert.fail('failed frame delivered'), 1));
    } else {
      queue.submit = () => { throw error; };
    }
    const terminating = assert.rejects(call('gxm-terminate', []), reason => reason === error);
    await turn();
    if (rejectMap) {
      const waiting = assert.rejects(scene.waitForCapacity(), reason => reason === error);
      rejectMap(error);
      await waiting;
    }
    await terminating;
    await assert.rejects(scene.waitForCapacity(), reason => reason === error);
    assert.equal(scene.sceneStats().device, 'error');
    await queue.drain();
  });
}

test('ordered termination flushes the last scene and retires its target before CPU presentation', async t => {
  const { scene, commands, queue, clock } = await sceneFixture();
  const { call } = bridgeFixture(t, scene);
  assert(scene.trySubmitScene(commands(...colorPass(0x1000)), empty, empty));
  const terminate = call('gxm-terminate', []);
  const present = call('gxm-present', [0x1000]);
  assert.equal(await terminate, 0);
  assert.equal(await present, 0);
  assert(!scene.hasTarget(0x1000));
  clock.advance(100);
  assert.equal(queue.submissions.length, 1);
  assert(queue.submissions[0][0][0][1].descriptor.colorAttachments[0].view.texture.destroyed);
  await queue.drain();
});

test('reinitialization waits for both surface writes and pending frame callbacks', async () => {
  const { scene, commands, queue, device, buffers } = await sceneFixture();
  const maps = pendingMaps(device), events = [];
  assert(scene.trySubmitScene(commands(...colorPass(0x1000)), empty, empty));
  assert(scene.presentTarget(0x1000, () => events.push('frame'), 1));
  const read = scene.readTarget(0x1000, 1, 1, 4, () => events.push('write'));
  await turn();
  const init = scene.init({ submissionProtocol: 2 }).then(() => events.push('init'));
  maps[0]();
  await turn();
  assert.deepEqual(events, ['frame']);
  assert(scene.hasTarget(0x1000));
  maps[1]();
  await Promise.all([read, init]);
  assert.deepEqual(events, ['frame', 'write', 'init']);
  assert(!scene.hasTarget(0x1000));
  assert(buffers.slice(-2).every(b => b.destroyed));
  await queue.drain();
});

test('a new GXM session retires outstanding targets and shader IDs', async () => {
  const { scene, device, stream, bytes, queue } = await sceneFixture();
  await scene.registerProgram(1, 'fixture', false);
  assert(scene.trySubmitScene(stream(0x1000, 1), empty, bytes));
  await scene.init({ submissionProtocol: 2 });
  assert.equal(queue.submissions.length, 1);
  assert.equal(scene.hasTarget(0x1000), false);
  assert(queue.writes[0][3].destroyed);
  device.createShaderModule = () => ({
    getCompilationInfo: async () => ({ messages: [{ type: 'error', message: 'second session' }] }),
  });
  await assert.rejects(scene.registerProgram(1, 'different program', false), /second session/);
  await queue.drain();
});

test('idle submit failure releases resources and poisons future work', async () => {
  const { scene, clock, queue, commands, buffers, bytes, notices } = await sceneFixture();
  queue.submit = () => { throw new Error('idle submit error'); };
  assert(scene.trySubmitScene(commands(...colorPass(0x1000)), bytes, empty));
  clock.advance(24);
  assert(buffers.every(buffer => buffer.destroyed));
  assert.equal(notices.length, 1);
  await assert.rejects(scene.waitForCapacity(), /idle submit error/);
  assert.throws(() => scene.presentTarget(0x1000, () => {}, 0), /idle submit error/);
});

async function blendDraw({ fragment = 'fragColorSnapshot', stride = 8, indexSize = 2, topology = 0,
  vertices = [[0, 0], [1, 0], [0, 1], [1, 1]], indices = [0,1,2,2,1,3, 0,1,2,2,1,3],
  blend = [15, 0, 0, 1, 0, 1, 0], format = 0 }) {
  const { scene, commands, queue, clock, textures } = await sceneFixture({ transient: true });
  await scene.registerProgram(1, 'vertex', false);
  await scene.registerProgram(2, fragment, true);
  const base = (indices.length * indexSize + 3) & ~3;
  const data = new Uint8Array(Math.max(1040, base + vertices.length * stride));
  const Index = indexSize === 2 ? Uint16Array : Uint32Array;
  new Index(data.buffer, 0, indices.length).set(indices);
  const view = new DataView(data.buffer);
  vertices.forEach(([x, y], i) => {
    view.setFloat32(base + stride * i, x, true);
    view.setFloat32(base + stride * i + 4, y, true);
  });
  const pass = colorPass(0x1000, 1, 1, 2).slice(0, -1);
  pass[2] = format;
  pass[5] = 1;
  const words = draw(0, 1, indexSize, { blend, topology, count: indices.length, streams: [[stride, base, stride * vertices.length]] });
  const start = textures.length;
  const stream = commands(...pass, ...words, 4);
  await scene.prepareScenePipelines(stream);
  assert(scene.trySubmitScene(stream, data, empty, true));
  clock.advance(24);
  await queue.drain();
  const encoded = queue.submissions[0][0];
  const passes = encoded.filter(([name]) => name === 'pass').map(([, p]) => p);
  return { passes, draws: passes.flatMap(p => p.draws), stats: scene.sceneStats(),
    copies: encoded.filter(([name]) => name === 'copy').length, textures: textures.slice(start) };
}

for (const [stride, indexSize] of [[8, 2], [12, 4], [10, 2], [14, 4]]) {
  test(`snapshot quads split at the overlap, stride ${stride}, index bytes ${indexSize}`, async () => {
    const { draws, copies, stats } = await blendDraw({ stride, indexSize });
    assert.deepEqual(draws, [[6, 1, 0], [6, 1, 6]]);
    assert.equal(copies, 2);
    assert.equal(stats.drawParts, 2);
  });
}

test('disjoint triangle bounds grow in both directions and retain the first triangle', async () => {
  const vertices = [];
  for (let i = 0; i < 200; ++i) {
    const x = i & 1 ? i * 2 : -i * 2;
    vertices.push([x, 0], [x + 1, 0], [x, 1]);
  }
  const indices = vertices.map((_, i) => i);
  assert.deepEqual((await blendDraw({ vertices, indices })).draws, [[600, 1, 0]]);
  indices.push(0, 1, 2);
  assert.deepEqual((await blendDraw({ vertices, indices })).draws, [[600, 1, 0], [3, 1, 600]]);
});

test('strip restarts at an even triangle and retains the two connecting indices', async () => {
  const { draws } = await blendDraw({ topology: 1, indices: [0,1,2,3,0,1] });
  assert.deepEqual(draws, [[4, 1, 0], [4, 1, 2]]);
});

const lowered = { wgsl: 'source', blendState: 0x10000002 | 7 << 2 | 1 << 6 | 1 << 9 | 4 << 12 | 5 << 16 | 1 << 20 | 5 << 24 };
test('hardware blending intersects guest and SOP masks and keeps transient depth in one pass', async () => {
  const { passes, copies, stats, textures } = await blendDraw({ fragment: lowered, blend: [11, 0, 0, 1, 0, 1, 0] });
  assert.equal(passes.length, 1);
  assert.equal(copies, 0);
  assert.equal(stats.colorSnapshots, 0);
  assert.equal(stats.drawParts, 0);
  assert.equal(textures.length, 2);
  const depth = passes[0].descriptor.depthStencilAttachment;
  assert.equal(depth.depthStoreOp, 'discard');
  assert.equal(depth.view.texture.descriptor.usage, 8 | 16);
  const target = passes[0].pipeline.descriptor.fragment.targets[0];
  assert.equal(target.writeMask, 5);
  assert.equal(target.blend.color.srcFactor, 'src-alpha');
  assert.equal(target.blend.color.dstFactor, 'one-minus-src-alpha');
  assert.equal(target.blend.alpha.srcFactor, 'one');
  assert.equal(target.blend.alpha.dstFactor, 'one-minus-src-alpha');
});

test('incompatible targets and guest blends select the snapshot shader during lookahead and draw', async () => {
  for (const options of [{ format: 0x01000000 }, { format: 0x60800000 }, { blend: [15, 2, 1, 1, 1, 1, 0] }]) {
    const { passes, copies, stats } = await blendDraw({ ...options, fragment: lowered });
    assert.equal(copies, 2);
    assert.equal(stats.drawParts, 2);
    assert.equal(passes[0].descriptor.depthStencilAttachment.depthStoreOp, 'store');
    assert.equal(passes[0].descriptor.depthStencilAttachment.view.texture.descriptor.usage, 8);
    assert.equal(passes[2].descriptor.depthStencilAttachment.depthStoreOp, 'discard');
    assert.equal(passes[2].pipeline.descriptor.fragment.module.code, 'fragColorSnapshot');
  }
});

test('dead reads preserve guest blending and contradictory metadata rejects registration', async () => {
  const { passes, copies } = await blendDraw({ fragment: { wgsl: 'dead', blendState: 1 }, blend: [15, 2, 1, 1, 1, 1, 0] });
  assert.equal(copies, 0);
  assert.equal(passes[0].pipeline.descriptor.fragment.targets[0].blend.color.operation, 'subtract');
  await assert.rejects(blendDraw({ fragment: { ...lowered, wgsl: 'fragColorSnapshot' } }), /combines a color snapshot/);
});

test('watchdog spans outstanding probes and stops when drained', async t => {
  t.mock.timers.enable({ apis: ['setInterval', 'Date'] });
  const start = t.mock.method(globalThis, 'setInterval');
  const stop = t.mock.method(globalThis, 'clearInterval');
  const device = fakeQueue();
  const queue = new GpuQueue(device, { now: Date.now, timeoutMs: 50 });
  queue.submit([]); queue.submit([]);
  t.mock.timers.tick(40);
  await device.complete();
  t.mock.timers.tick(10);
  assert.equal(queue.failure, null);
  await device.drain();
  assert.equal(start.mock.callCount(), 1);
  assert.equal(stop.mock.callCount(), 1);
  t.mock.timers.tick(100);
  assert.equal(queue.failure, null);
});

test('delayed pipeline at ring wrap holds tail and orders concurrent present and read', async t => {
  const events = [], compile = Promise.withResolvers();
  const { push, barrier, header } = await ringFixture(t, {
    prepareScenePipelines: words => words[0] === 1 ? compile.promise : null,
    trySubmitScene(words) { events.push(words[0]); return true; },
    presentTarget() { events.push('present'); return true; },
    readTarget() { events.push('read'); },
  }, 0xffffffff);
  push(1);
  const present = barrier('gxm-present', [1, 0, header[0]]);
  push(2);
  const read = barrier('gxm-read', [1, 12, 1, 1, 4, header[0]]);
  await turn();
  assert.deepEqual(events, []);
  assert.equal(header[1], -1);
  compile.resolve();
  await Promise.all([present, read]);
  assert.deepEqual(events, [1, 'present', 2, 'read']);
  assert.equal(header[1], 1);
});

async function pendingPipelineFixture(limit = 2) {
  const saves = [];
  const fixture = await sceneFixture({ limit, adapter: {
    shaderHash: bytes => String(bytes[0]),
    translate: bytes => ({ wgsl: bytes[0] === 1 ? 'vertex' : 'fragment' }),
    loadPipelineRecipes: () => [],
    savePipelineRecipes: (title, recipes) => saves.push([title, ...recipes.keys()]),
  } });
  const { scene, commands, device } = fixture;
  await scene.init({ submissionProtocol: 2, titleId: 'titleA' });
  await scene.registerProgram(1, [1], false);
  await scene.registerProgram(2, [2], true);
  const compiles = [];
  device.createRenderPipelineAsync = descriptor => {
    const deferred = Promise.withResolvers();
    compiles.push({ ...deferred, descriptor });
    return deferred.promise;
  };
  device.createRenderPipeline = () => assert.fail('synchronous draw pipeline');
  const pass = colorPass(0x1000).slice(0, -1);
  const words = commands(...pass, ...draw(0, 1), ...draw(0, 1), ...draw(0, 1, 2, { topology: 1 }), 4);
  return { ...fixture, words, compiles, saves };
}

test('continuous pipeline discoveries flush 500 ms after the first unsaved recipe', async () => {
  const { scene, commands, compiles, saves, clock } = await pendingPipelineFixture();
  const discover = async mask => {
    const state = draw(0, 1, 2, { blend: [mask, 0, 0, 1, 0, 1, 0] });
    const pending = scene.prepareScenePipelines(commands(...colorPass(0x1000).slice(0, -1), ...state, 4));
    compiles.at(-1).resolve({});
    await pending;
  };
  await discover(1);
  clock.advance(200);
  await discover(2);
  clock.advance(200);
  await discover(3);
  clock.advance(99);
  assert.deepEqual(saves, []);
  clock.advance(1);
  assert.equal(saves.length, 1);
  const [title, ...recipes] = saves[0];
  assert.equal(title, 'titleA');
  assert.equal(recipes.length, 3);
  clock.advance(100);
  await discover(4);
  clock.advance(500);
  assert.equal(saves.length, 2);
  assert.equal(saves[1].length, 2);
});

test('pipeline misses flush prior work, compile distinct descriptors together and resolve in draw order', async () => {
  const { scene, queue, words, commands, compiles } = await pendingPipelineFixture();
  assert(scene.trySubmitScene(commands(...colorPass(0x1000)), empty, empty));
  const pending = scene.prepareScenePipelines(words);
  assert(pending);
  assert.equal(queue.submissions.length, 1);
  assert.equal(queue.writes.length, 0);
  assert.equal(compiles.length, 2);
  compiles[1].resolve(compiles[1]);
  compiles[0].resolve(compiles[0]);
  await pending;
  assert(scene.trySubmitScene(words, new Uint8Array(1040), empty, true));
  await scene.terminate();
  await queue.drain();
  assert.deepEqual(queue.submissions[1][0][0][1].drawPipelines, [compiles[0], compiles[0], compiles[1]]);
  assert.equal(compiles.length, 2);
});

test('cached preflight detects an open batch conflict and retries after capacity returns', async () => {
  const { scene, commands, words, queue, compiles, bytes } = await pendingPipelineFixture(1);
  const data = new Uint8Array(1040);
  const rewrite = commands(3, 1, 1, 1, 1, 0, 4, ...words.subarray(1));
  const pending = scene.prepareScenePipelines(rewrite);
  for (const compile of compiles) compile.resolve(compile);
  await pending;
  assert(scene.trySubmitScene(rewrite, data, bytes, true));
  assert.equal(scene.prepareScenePipelines(rewrite), null);
  const writes = queue.writes.length;
  assert.equal(scene.trySubmitScene(rewrite, data, bytes, true), false);
  assert.equal(queue.submissions.length, 1);
  assert.equal(queue.writes.length, writes);
  await queue.complete();
  assert(scene.trySubmitScene(rewrite, data, bytes, true));
  assert.equal(queue.writes.length, writes * 2);
  assert.equal(compiles.length, 2);
  await scene.terminate();
  await queue.drain();
});

for (const reason of ['device lost', 'session ended', 'compile rejected']) {
  test(`pending pipeline fails promptly on ${reason} and ignores late results`, async () => {
    const { scene, words, compiles, lose, queue, clock, saves } = await pendingPipelineFixture();
    const failed = assert.rejects(scene.prepareScenePipelines(words), new RegExp(reason));
    if (reason === 'device lost') lose({ reason: 'destroyed' });
    else if (reason === 'session ended') {
      await scene.terminate();
      await scene.init({ submissionProtocol: 2, titleId: 'titleB' });
    }
    else compiles[0].reject(new Error(reason));
    await failed;
    for (const c of compiles) c.resolve(c);
    await turn();
    clock.advance(500);
    assert.deepEqual(saves, []);
    assert.equal(scene.sceneStats().pipelines, 0);
    assert.equal(queue.writes.length, 0);
    if (reason === 'session ended') assert(scene.hasCapacityForScene());
    else assert.throws(() => scene.hasCapacityForScene(), new RegExp(reason));
  });
}

test('a stage-swapped recipe cannot poison live vertex or fragment texture bindings', async () => {
  const vs = 'a'.repeat(64), fs = 'b'.repeat(64);
  const shader = hash => ({ wgsl: hash === vs ? '@group(2) @binding(6)' : '@group(3) @binding(30)' });
  const hash = bytes => bytes[0] === 1 ? vs : fs;
  let recipes = [];
  const { scene, commands, device, logs } = await sceneFixture({ adapter: {
    shaderHash: hash, translate: bytes => shader(hash(bytes)), readCachedShader: shader,
    loadPipelineRecipes: () => recipes,
    savePipelineRecipes: (_, batch) => { recipes = Array.from(batch.values()); },
  } });
  const options = { submissionProtocol: 2, titleId: 'TITLE' };
  const words = commands(...colorPass(0x1000).slice(0, -1), ...draw(0, 1), 4);
  async function register() {
    await scene.registerProgram(1, [1], false);
    await scene.registerProgram(2, [2], true);
    await scene.prepareScenePipelines(words);
  }
  await scene.init(options);
  await register();
  await scene.terminate();
  const [recipe] = recipes;
  const { schema, stateWords, targetFormat, depthFormat } = recipe;
  const recipeKey = JSON.stringify([schema, fs, vs, stateWords, targetFormat, depthFormat]);
  recipes = [{ ...recipe, vsHash: fs, fsHash: vs, recipeKey }];
  const layouts = [];
  device.createRenderPipelineAsync = async descriptor => {
    if (descriptor.vertex.module.code === shader(fs).wgsl) throw new Error('swapped stages');
    layouts.push(descriptor.layout.bindGroupLayouts);
    return {};
  };
  await scene.init({ ...options, logger: line => logs.push(line) });
  await turn();
  assert(logs.some(line => line.includes('pre-warm skipped: swapped stages')));
  await register();
  assert.deepEqual(Array.from(layouts[0][2].entries, e => e.binding), [6, 7]);
  assert.deepEqual(Array.from(layouts[0][3].entries, e => e.binding), [30, 31]);
});

test('stable recipe promotion reuses both shader variants and pipelines across changed program IDs', async () => {
  const saves = [], translations = [], reads = [];
  const shader = (hash, snapshot) => hash === '1' ? { wgsl: 'vertex' }
    : snapshot ? { wgsl: 'fragColorSnapshot' } : lowered;
  const adapter = {
    shaderHash: bytes => String(bytes[0]),
    translate(bytes, { requireSnapshot }) {
      translations.push(bytes[0]);
      return shader(String(bytes[0]), requireSnapshot);
    },
    readCachedShader(hash, formats, snapshot) {
      reads.push([hash, snapshot]);
      return shader(hash, snapshot);
    },
    loadPipelineRecipes: title => saves.filter(r => r.title === title),
    savePipelineRecipes(title, recipes) {
      for (const [recipeKey, recipe] of recipes) saves.push({ title, recipeKey, ...recipe });
    },
  };
  const { scene, device, commands, clock } = await sceneFixture({ adapter });
  const options = { submissionProtocol: 2, titleId: 'TITLE' };
  const register = async id => {
    await scene.registerProgram(id, [1], false);
    await scene.registerProgram(id + 1, [2], true);
    const pass = colorPass(0x1000).slice(0, -1);
    pass[2] = 0x01000000;
    pass[5] = 1;
    const state = draw(0, 1);
    state[1] = id; state[2] = id + 1;
    return commands(...pass, ...state, 4);
  };
  await scene.init(options);
  await scene.prepareScenePipelines(await register(123));
  assert.equal(saves.length, 0);
  clock.advance(500);
  assert.equal(saves.length, 1);
  const recipe = saves[0];
  assert.deepEqual([recipe.schema, recipe.vsHash, recipe.fsHash, recipe.targetFormat, recipe.depthFormat],
    [1, '1', '2', 'rgba16float', 'depth24plus-stencil8']);
  assert.equal(recipe.stateWords.length, 31);
  assert(!recipe.stateWords.includes(123));
  const warm = Promise.withResolvers();
  let calls = 0;
  device.createRenderPipelineAsync = descriptor => {
    ++calls;
    assert.equal(descriptor.fragment.module.code, 'fragColorSnapshot');
    return warm.promise;
  };
  await scene.init(options);
  await turn();
  assert.equal(calls, 1);
  const words = await register(456);
  const pending = scene.prepareScenePipelines(words);
  assert(pending);
  warm.resolve({});
  await pending;
  assert.equal(scene.prepareScenePipelines(await register(789)), null);
  assert.equal(calls, 1);
  assert.deepEqual(translations, [1, 2, 2]);
  assert.deepEqual(reads, [['1', false], ['2', false], ['2', true]]);
});

test('cached scenes advance tail without microtask gaps', async t => {
  const events = [];
  const { push, drain } = await ringFixture(t, {
    trySubmitScene(words) {
      events.push(words[0]);
      if (words[0] === 1) queueMicrotask(() => events.push('yield'));
      return true;
    },
  });
  push(1); push(2);
  await drain();
  assert.deepEqual(events, [1, 2, 'yield']);
});

test('speculative pipeline work is bounded and cannot cross a title change', async () => {
  let recipes = [];
  const adapter = {
    shaderHash: bytes => String(bytes[0]),
    translate: () => ({ wgsl: 'fixture' }),
    readCachedShader: () => ({ wgsl: 'fixture' }),
    loadPipelineRecipes: title => title === 'ONE' ? recipes : [],
    savePipelineRecipes(title, batch) {
      assert.equal(title, 'ONE');
      recipes = Array.from(batch, ([recipeKey, recipe]) => ({ recipeKey, ...recipe }));
    },
  };
  const { scene, device, commands } = await sceneFixture({ adapter });
  const register = async titleId => {
    await scene.init({ titleId, submissionProtocol: 2 });
    await scene.registerProgram(1, [1], false);
    await scene.registerProgram(2, [2], true);
  };
  await register('ONE');
  const draws = Array.from({ length: 7 }, (_, i) =>
    draw(0, 1, 2, { blend: [i + 1, 0, 0, 1, 0, 1, 0] }));
  const words = commands(...colorPass(0x1000).slice(0, -1), ...draws.flat(), 4);
  await scene.prepareScenePipelines(words);
  await scene.terminate();
  assert.equal(recipes.length, draws.length);
  const compiles = [];
  device.createRenderPipelineAsync = () => {
    const deferred = Promise.withResolvers();
    compiles.push(deferred);
    return deferred.promise;
  };
  await register('ONE');
  await turn();
  assert.equal(compiles.length, 4);
  compiles[0].resolve({});
  await turn();
  assert.equal(compiles.length, 5);
  await register('TWO');
  for (const compile of compiles) compile.resolve({});
  await turn();
  assert.equal(compiles.length, 5);
  const pending = scene.prepareScenePipelines(words);
  assert.equal(compiles.length, 5 + draws.length);
  for (const compile of compiles.slice(5)) compile.resolve({});
  await pending;
});

test('pipeline rejection does not publish the slot or allow a later barrier', async t => {
  const { push, header, barrier } = await ringFixture(t, {
    prepareScenePipelines: () => Promise.reject(new Error('compile rejected')),
    trySubmitScene: () => assert.fail('encoded rejected scene'),
    presentTarget: () => assert.fail('presented after rejection'),
    readTarget: () => assert.fail('read after rejection'),
  });
  push(1);
  await Promise.all([
    assert.rejects(barrier('gxm-present', [1, 0, header[0]]), /compile rejected/),
    assert.rejects(barrier('gxm-read', [1, 12, 1, 1, 4, header[0]]), /compile rejected/),
  ]);
  assert.equal(header[1], 0);
  assert.equal(header[4], 1);
});
