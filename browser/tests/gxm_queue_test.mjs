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
    writeBuffer(buffer, offset, data) { writes.push(['buffer', [...data]]); },
    writeTexture(target, data) { writes.push(['texture', [...data]]); },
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

test('bounded window, exact completion watermark, eager tail probes and ordered retry', async () => {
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

test('loss, completion rejection and missing completion release waiters without allowing more work', async () => {
  for (const kind of ['lost', 'rejected', 'timeout', 'synchronous-error']) {
    const deviceQueue = fakeQueue();
    if (kind === 'synchronous-error') deviceQueue.onSubmittedWorkDone = () => { throw new Error(kind); };
    const queue = new GpuQueue(deviceQueue, { maxInFlight: 1, timeoutMs: kind === 'timeout' ? 10 : 15000 });
    queue.submit(['A']);
    const waiter = assert.rejects(queue.waitForCapacity(), /lost|rejected|progress|synchronous-error/);
    if (kind === 'lost') queue.fail(new Error('lost'));
    if (kind === 'rejected') deviceQueue.probes.shift().reject(new Error('rejected'));
    await waiter;
    assert.throws(() => queue.submit(['B']));
    await deviceQueue.drain();
    assert.equal(queue.snapshot().completedSerial, 0, 'late completions cannot revive a failed queue');
  }
});

test('zero explicitly disables capacity limiting, but retains completion accounting', async () => {
  const deviceQueue = fakeQueue();
  const queue = new GpuQueue(deviceQueue, { maxInFlight: 0 });
  for (let i = 0; i < 20; ++i) queue.submit([i]);
  assert.equal(queue.hasCapacity(), true);
  await deviceQueue.drain();
  assert.equal(queue.snapshot().inFlight, 0);
});

async function sceneFixture() {
  const queue = fakeQueue();
  let lose;
  const buffers = [], textures = [];
  const device = {
    queue,
    features: new Set(),
    limits: { maxSampledTexturesPerShaderStage: 17, maxBufferSize: 1 << 28 },
    lost: new Promise(resolve => { lose = resolve; }),
    addEventListener() {},
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBindGroupLayout: x => x,
    createPipelineLayout: x => x,
    createBindGroup: x => x,
    createSampler: x => x,
    createShaderModule: x => x,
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
            setBindGroup(index, group) { this.group = group; },
            setViewport() {}, setScissorRect() {}, draw(count) { this.vertices = count; }, end() {} };
          commands.push(['pass', pass]);
          return pass;
        },
        copyTextureToTexture(...args) { commands.push(['copy', ...args]); },
        copyTextureToBuffer() { commands.push(['readback']); },
        finish: () => commands,
      };
    },
  };
  const notices = [];
  const context = vm.createContext({ URL, performance, setTimeout, clearTimeout, console,
    self: { location: { href: 'https://test/worker.js?maxInFlight=2' } },
    navigator: { gpu: { requestAdapter: async () => ({ info: {}, features: new Set(),
      limits: { maxSampledTexturesPerShaderStage: 17, maxBufferSize: 1 << 28 },
      requestDevice: async () => device }),
      getPreferredCanvasFormat: () => 'bgra8unorm' } },
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
    GPUTextureUsage: { TEXTURE_BINDING: 1, COPY_DST: 2, COPY_SRC: 4, RENDER_ATTACHMENT: 8 },
    GPUBufferUsage: { VERTEX: 1, INDEX: 2, UNIFORM: 4, STORAGE: 8, COPY_DST: 16, MAP_READ: 32 },
    GPUMapMode: { READ: 1 },
    vita3kWebOnGxmDevice: info => notices.push(info),
  });
  const source = await readFile(new URL('../web/gxm_scene.js', import.meta.url), 'utf8');
  const module = new vm.SourceTextModule(source, { context });
  await module.link(async specifier => {
    if (specifier === './gxp_shader_adapter.js')
      return new vm.SourceTextModule(`export async function createGXPShaderAdapter() {
        return { translate: async () => ({ wgsl: 'fixture' }) };
      }`, { context });
    assert.equal(specifier, './gpu_queue.js');
    return new vm.SourceTextModule(await readFile(new URL('../web/gpu_queue.js', import.meta.url), 'utf8'), { context });
  });
  await module.evaluate();
  const scene = module.namespace;
  await assert.rejects(scene.init({}), /rebuild vita3k_web_dist/, 'stale Wasm must fail before drawing');
  await scene.init({ submissionProtocol: 1, logger() {} });
  queue.writes.length = 0;
  let canvasAcquisitions = 0;
  scene.attachCanvas({ width: 1, height: 1, getContext: () => ({ configure() {},
    getCurrentTexture() { ++canvasAcquisitions; return device.createTexture({ canvas: true }); } }) });
  // Typed arrays must belong to the consumer's realm (as they do in a Worker).
  function commands(...words) {
    context.fixtureWords = [0x31535847, ...words];
    return vm.runInContext('new Uint32Array(fixtureWords)', context);
  }
  function stream(address, textureId) {
    return commands(3, textureId, 1, 1, 1, 0, 4, ...colorPass(address));
  }
  return { scene, device, queue, notices, buffers, textures, lose, stream, commands, canvasAcquisitions: () => canvasAcquisitions,
    bytes: vm.runInContext('new Uint8Array([10, 20, 30, 255])', context) };
}

function colorPass(address, scale = 1, renderScale = 1, snapshot = 0) {
  return [1, address, 0, 1, 1, 0, 0, 0, 0, 0x3f800000, 0, 0, 0, snapshot, scale, renderScale, 4];
}

test('scale changes preserve the loaded color target and keep encoder inputs alive until submit', async () => {
  const { scene, queue, commands, bytes } = await sceneFixture();
  const address = 0x1000;
  const submit = queue.submit;
  queue.submit = batches => {
    for (const [kind, unsubmitted] of batches[0]) {
      if (kind === 'pass') assert(!unsubmitted.descriptor.colorAttachments[0].view.texture.destroyed);
      else assert(!unsubmitted.texture.destroyed);
    }
    submit(batches);
  };
  const words = commands(...colorPass(address, 2), ...colorPass(address), ...colorPass(address, 2), ...colorPass(address, 2, 2));
  assert(scene.trySubmitScene(words, bytes));
  await queue.drain();
  const batch = queue.submissions[0][0];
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
  assert(scene.trySubmitScene(commands(...colorPass(0x1000, 2, 2), ...colorPass(0x1000, 4, 4)), bytes));
  await queue.drain();
  const code = queue.submissions[0][0][1][1].pipeline.descriptor.fragment.module.code;
  assert(code.includes('return textureLoad(image, vec2u(position.xy) / 2u, 0);'));
});

for (const [from, to] of [[4, 3], [3, 4]]) {
  test(`scale ${from} to ${to} averages all source RGBA samples per guest texel`, async () => {
    const { scene, queue, commands, bytes } = await sceneFixture();
    assert(scene.trySubmitScene(commands(...colorPass(0x1000, from, from), ...colorPass(0x1000, to, to)), bytes));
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
    const fail = () => { throw new Error(stage); };
    if (stage === 'finish') {
      const create = device.createCommandEncoder;
      device.createCommandEncoder = () => ({ ...create(), finish: fail });
    }
    if (stage === 'submit') queue.submit = fail;
    assert.throws(() => scene.trySubmitScene(words, bytes), stage === 'encode' ? /unknown GXM scene command 99/ : { message: stage });
    const [target, resolved, snapshot, region, replacement, texels, mask, current] = textures.slice(start);
    for (const texture of [target, resolved, snapshot, region, texels, mask]) assert(texture.destroyed);
    assert(!replacement.destroyed && !current.destroyed);
    assert.equal(buffers.at(-1).bytes.byteLength, 16);
    assert(buffers.at(-1).destroyed);
    assert.equal(scene.sceneStats().scenes, 0);
  });
}

test('shader cache keys identify the compiler instantiated by the loader', { timeout: 10000 }, async t => {
  const loader = new URL('../../build/pages/shaders/gxp_compiler.mjs', import.meta.url);
  const empty = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0);
  const built = existsSync(loader);
  const binary = built ? await readFile(new URL('gxp_compiler.wasm', loader)) : empty;
  const compilerURL = built ? loader.href :
    'data:text/javascript,export default o => new Promise(resolve => o.instantiateWasm({}, resolve))%0A//compiler.mjs';
  const load = () => createGXPShaderAdapter({ compilerURL, nagaURL: 'naga', wasiShimURL: 'data:text/javascript,export {}' });
  let fetched = Uint8Array.of(1);
  t.mock.method(globalThis, 'fetch', async url => new Response(url === 'naga' ? empty : fetched));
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
    return success({ spirv: Uint8Array.of(1), wgsl: 'cached' });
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
    assert.equal((await adapter.translate(new Uint8Array(156))).wgsl, 'cached');
  }
  assert.equal(keys.length, 3);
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

function bridgeFixture(t, gxm) {
  t.mock.method(globalThis, 'setInterval', () => {});
  const memory = new SharedArrayBuffer(64);
  const fields = new Uint32Array(memory);
  fields[0] = 0x12345678;
  const module = {
    vita3kGxm: { supportsSharedUploads: () => true, hasCapacityForScene: () => true, ...gxm },
    vita3kHostBytes: (offset, length) => new Uint8Array(memory, offset, length),
    vita3kHostOffset: offset => offset,
  };
  installThreadBridge(module, () => {});
  return { call: module.vita3kThreadCall, fields, module };
}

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
  const submit = () => call('gxm-submit', [4, 1, 8, 4]);
  const pending = [submit(), submit(), call('gxm-read', [1, 12, 1, 1, 4]), call('gxm-present', [1]), call('gxm-capacity', [])];
  const results = Promise.allSettled(pending);
  await turn();
  const error = new Error('device lost');
  rejectWait(error);
  for (const result of await results) assert.deepEqual(result, { status: 'rejected', reason: error });
  assert.deepEqual(calls, ['capacity', 'wait']);
  assert.equal(fields[3], 0);
  module.vita3kNullGpu = true;
  await call('gxm-init', []);
  assert.equal(await submit(), 0);
});

test('shader translation errors do not poison later scene submissions', async t => {
  let submitted = false;
  const { call } = bridgeFixture(t, {
    async registerProgram() { throw new Error('bad shader'); },
    trySubmitScene() { submitted = true; return true; },
  });
  const program = assert.rejects(call('gxm-program', [1, 4, 4, 0]), /bad shader/);
  assert.equal(await call('gxm-submit', [4, 1, 8, 4]), 0);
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
      assert.rejects(call('gxm-submit', [4, 1, 8, 4]), { message: operation }),
    ]);
    assert(!submitted);
  });
}

test('legacy posted slot stays busy through a capacity wait and releases on acceptance', async t => {
  let resume;
  const { call, fields } = bridgeFixture(t, {
    hasCapacityForScene: () => !!resume,
    waitForCapacity: () => new Promise(resolve => { resume = resolve; }),
    trySubmitScene() { assert.equal(fields[3], 1); return true; },
  });
  fields[3] = 1;
  const result = call('gxm-submit-async', [4, 1, 8, 4, 12]);
  await turn();
  assert.equal(fields[3], 1);
  resume();
  assert.equal(await result, 0);
  assert.equal(fields[3], 0);
  assert.equal(fields[0], 0x12345678);
});

test('legacy posted scenes release both failed and queued slots without a sixth argument', async t => {
  const calls = [];
  const { call, fields } = bridgeFixture(t, {
    trySubmitScene() { calls.push('submit'); throw new Error('bad scene'); },
    presentTarget() { calls.push('present'); return true; },
  });
  fields.set([1, 1], 3);
  const posted = busy => call('gxm-submit-async', [4, 1, 8, 4, busy, 0, 0, 0]);
  const results = await Promise.all([posted(12), posted(16), assert.rejects(call('gxm-present', [1]), /bad scene/)]);
  assert.deepEqual(results.slice(0, 2), [-1, -1]);
  assert.deepEqual(calls, ['submit']);
  assert.deepEqual([...fields.subarray(3, 5)], [0, 0]);
  assert.equal(fields[0], 0x12345678);
});

for (const operation of ['gxm-submit', 'gxm-present']) {
  test(`${operation} records time spent waiting for rejected capacity`, async t => {
    let now = 0;
    t.mock.method(performance, 'now', () => now);
    const { call, fields } = bridgeFixture(t, {
      hasCapacityForScene: () => false,
      presentTarget: () => null,
      async waitForCapacity() { now += 2.5; throw new Error('device lost'); },
    });
    fields.fill(0xffffffff, 3);
    const submit = operation === 'gxm-submit';
    await assert.rejects(call(operation, submit ? [4, 1, 8, 4, 12, 16] : [1, 12]), /device lost/);
    assert.equal(fields[3], 2500);
    if (submit) assert.equal(fields[4], 0);
  });
}

test('coordinator timing separates retries from acceptance and ignores absent out-pointers', async t => {
  let now = 0, waits = 0;
  t.mock.method(performance, 'now', () => now);
  const { call, fields } = bridgeFixture(t, {
    hasCapacityForScene: () => waits !== 2,
    trySubmitScene(words, data) {
      assert.equal(words.buffer, fields.buffer);
      assert.equal(data.buffer, fields.buffer);
      now += 1.25;
      return !waits;
    },
    presentTarget() { now += 4; return waits ? null : true; },
    async waitForCapacity() { --waits; now += 3; },
  });
  for (const retries of [0, 2]) {
    fields.fill(0xffffffff, 3);
    waits = retries;
    assert.equal(await call('gxm-submit', [4, 1, 8, 4, 12, 16]), 0);
    assert.equal(fields[3], 3000 * retries);
    assert.equal(fields[4], 1250);
    waits = retries;
    assert.equal(await call('gxm-present', [1, 20]), 1);
    assert.equal(fields[5], 3000 * retries);
  }
  assert.equal(await call('gxm-submit', [4, 1, 8, 4, 0, 0]), 0);
  assert.equal(await call('gxm-present', [1, 0]), 1);
  assert.equal(fields[0], 0x12345678);
});

test('scene and presentation retries preserve every stream/upload, including alternating targets', async () => {
  const f = await sceneFixture();
  const { scene, queue, stream, bytes } = f;
  const A = 0x1000, B = 0x2000;
  assert.equal(scene.trySubmitScene(stream(A, 1), bytes), true);
  assert.equal(scene.trySubmitScene(stream(B, 2), bytes), true);
  const writesBefore = queue.writes.length;
  assert.equal(scene.trySubmitScene(stream(A, 3), bytes), false);
  const frames = [];
  const frame = (...args) => frames.push(args);
  assert.equal(scene.presentTarget(A, frame, 0), null, 'busy is distinct from missing GPU target');
  assert.equal(f.canvasAcquisitions(), 0, 'busy present does not acquire/overwrite canvas');
  assert.equal(frames.length, 0);
  assert.equal(queue.writes.length, writesBefore, 'busy scene does not mutate GPU resources');
  await queue.complete();
  assert.equal(scene.trySubmitScene(stream(A, 3), bytes), true);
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
  assert.equal(stats.submitSerial, 6, 'scenes AND blits are accounted for');
  assert.equal(stats.peakInFlight, 2);
  assert.equal(stats.droppedScenes, 0);
});

test('canvas + pixel readback share one bounded submission; surface sync waits too', async () => {
  const f = await sceneFixture();
  const { scene, queue, stream, bytes } = f;
  scene.trySubmitScene(stream(0x1000, 1), bytes);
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
  f.scene.trySubmitScene(f.stream(0x1000, 1), f.bytes);
  f.scene.trySubmitScene(f.stream(0x2000, 2), f.bytes);
  const wait = assert.rejects(f.scene.waitForCapacity(), /device lost/);
  f.lose({ reason: 'destroyed', message: 'test loss' });
  await wait;
  assert.throws(() => f.scene.trySubmitScene(f.stream(0x1000, 3), f.bytes), /device lost/);
  assert.equal(f.notices.length, 1);
  await f.queue.drain();
});
