// Real WebGPU pixel regression. Exercises the production consumer/queue under
// saturation, including persistent partial updates to alternating targets.
// Fixed WGSL isolates queue behavior. Blend comparisons use real GXP.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const dist = resolve(process.env.GXM_RUNTIME_DIST || 'build/web64/dist');

const server = createServer(async (req, res) => {
  const path = new URL(req.url, 'http://localhost').pathname;
  res.setHeader('Content-Type', path === '/' ? 'text/html' : path.endsWith('.wasm') ? 'application/wasm' : 'text/javascript');
  if (path === '/') return res.end('<!doctype html><canvas id="screen"></canvas>');
  if (path === '/gxp_shader_adapter.js')
    return res.end(`import { createGXPShaderAdapter as create } from './adapter.js';
      export async function createGXPShaderAdapter(options) {
        const adapter = await create(options);
        return { translate: (input, hints) => typeof input === 'string' ? { wgsl: input }
          : input.reference ? adapter.translate(input.reference, { ...hints, requireSnapshot: true })
          : adapter.translate(input, hints) };
      }`);
  try {
    if (path.startsWith('/shaders/')) return res.end(await readFile(dist + path));
    if (path === '/fixtures.js') return res.end(await readFile(new URL('./gxp_blend_lower_test.mjs', import.meta.url)));
    if (!['/gxm_scene.js', '/gpu_queue.js', '/adapter.js'].includes(path)) { res.writeHead(404); return res.end(); }
    res.end(await readFile(new URL('../web' + (path === '/adapter.js' ? '/gxp_shader_adapter.js' : path), import.meta.url)));
  }
  catch { res.writeHead(404); res.end(); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE_URL || 'playwright');
let browser;
try {
  browser = await chromium.launch({ headless: true,
    args: ['--no-sandbox', '--enable-unsafe-webgpu', '--use-angle=swiftshader', '--enable-features=Vulkan', '--disable-vulkan-surface'],
    ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE } : {}),
  });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  await page.goto(`http://127.0.0.1:${server.address().port}/?maxInFlight=1`);
  const result = await page.evaluate(async () => {
    const scene = await import('./gxm_scene.js');
    GPUDevice.prototype.createRenderPipeline = () => { throw new Error('unexpected synchronous render pipeline'); };
    const logs = [];
    await scene.init({ submissionProtocol: 2, logger: m => logs.push(m),
      compilerURL: '/shaders/gxp_compiler.mjs', nagaURL: '/shaders/naga.wasm', wasiShimURL: '/shaders/wasi/index.js' });
    await scene.attachCanvas(document.querySelector('#screen'));
    const MAGIC = 0x32535847;
    const empty = new Uint8Array();
    function target(address) {
      return new Uint32Array([MAGIC, 1, address, 0, 2, 1, 0, 0, 0, 0, 0x3f800000, 0, 0, 0, 0, 1, 1, 4]);
    }
    function texel(address, x) {
      return new Uint32Array([MAGIC, 7, address, x, 0, 1, 1, 0, 0xffffffff]);
    }
    async function submit(words, bytes) {
      await scene.prepareScenePipelines(words);
      while (!scene.trySubmitScene(words, empty, bytes, true)) await scene.waitForCapacity();
    }
    const A = 0x1000, B = 0x2000;
    // The transfer pipeline miss flushes both passes and fills the one slot.
    const first = scene.trySubmitScene(target(A), empty, empty);
    const second = scene.trySubmitScene(target(B), empty, empty);
    const transfer = texel(A, 0);
    const compiling = scene.prepareScenePipelines(transfer);
    const busy = scene.hasCapacityForScene();
    await compiling;
    await scene.waitForCapacity();
    if (!scene.trySubmitScene(transfer, empty, new Uint8Array([255, 0, 0, 255]), true))
      throw new Error('prepared transfer retry refused');
    await submit(texel(B, 0), new Uint8Array([0, 0, 255, 255]));
    await submit(texel(A, 1), new Uint8Array([0, 255, 0, 255]));
    await submit(texel(B, 1), new Uint8Array([255, 255, 0, 255]));
    const frames = [];
    async function present(address) {
      let ready;
      const received = new Promise(resolve => { ready = resolve; });
      while (scene.presentTarget(address, (generation, width, height, pixels) => {
        frames.push({ generation, width, height, pixels: Array.from(pixels) }); ready();
      }, 1) === null) await scene.waitForCapacity();
      await received;
    }
    await present(A);
    await present(B);
    await present(A);
    let surface;
    await scene.readTarget(A, 2, 1, 4, pixels => { surface = Array.from(pixels.slice(0, 8)); });
    await scene.waitForCapacity();
    const stats = scene.sceneStats();

    await scene.registerProgram(1, `
      @vertex fn main_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
        return array<vec4f, 3>(vec4f(-1, -1, 0, 1), vec4f(3, -1, 0, 1), vec4f(-1, 3, 0, 1))[i];
      }`, false);
    await scene.registerProgram(2, `
      @group(3) @binding(30) var image: texture_2d<f32>;
      @group(3) @binding(31) var s: sampler;
      @fragment fn main_fs() -> @location(0) vec4f {
        return textureSample(image, s, vec2f(0.5));
      }`, true);
    const data = new Uint8Array(1040);
    new Uint16Array(data.buffer, 2, 3).set([0, 1, 2]);
    function draw(address, upload, { region, vertex = 1, fragment = 2, components = 1, count = 0,
      streams, attributes, blend = Array(6).fill(0) } = {}) {
      const slots = Array.from({ length: count }, (_, i) => i);
      const stride = 4 * components;
      streams ??= slots.map(i => [stride, 16 + i * stride * 3, stride * 3]);
      attributes ??= slots.map(i => [i, i, 0, 9, components]);
      return new Uint32Array([MAGIC, ...(upload ? [3, 5, 1, 1, 1, 0, 4] : []),
        ...(region ?? []), ...target(address).slice(1, -1),
        2, vertex, fragment, 0, 0, 15, ...blend, ...Array(13).fill(0), 0,
        streams.length, ...streams.flat(), attributes.length, ...attributes.flat(),
        2, 3, 2, 0, 0, 0x40000000, 0x3f800000, 0, 0, 2, 1,
        256, 512, 768, 16, 1024, 16, 1, 15, 5, 0, 0, 0, 2, 2, 0, 4]);
    }
    const red = Uint8Array.of(255, 0, 0, 255), blue = Uint8Array.of(0, 0, 255, 255);
    for (let i = 0; i < 9; ++i) {
      const words = draw(A, i === 0);
      const pending = scene.prepareScenePipelines(words);
      if (!!pending !== (i === 0)) throw new Error('only the first draw should compile');
      if (pending) await pending;
      if (!scene.trySubmitScene(words, data, i === 0 ? red : empty, true))
        throw new Error('unexpected flush in independent scenes');
    }
    await present(A);
    const frameSubmits = scene.sceneStats().submitSerial - stats.submitSerial;
    await scene.waitForCapacity();
    // The open draw only reads id 5. Its red pixels must survive a blue upload.
    if (!scene.trySubmitScene(draw(B, false), data, empty)) throw new Error('expected open batch');
    const rewrite = draw(A, true);
    if (scene.trySubmitScene(rewrite, data, blue)) throw new Error('rewrite skipped hazard flush');
    await scene.waitForCapacity();
    if (!scene.trySubmitScene(rewrite, data, blue)) throw new Error('rewrite retry refused');
    await present(A);
    await present(B);
    await scene.waitForCapacity();
    const pixels = [];
    async function readDraw(address, options) {
      const words = draw(address, false, options);
      await scene.prepareScenePipelines(words);
      while (!scene.trySubmitScene(words, data, empty, true)) await scene.waitForCapacity();
      await scene.readTarget(address, 2, 1, 4, mapped => pixels.push([...mapped.slice(0, 8)]));
      await scene.waitForCapacity();
    }
    // Eight scalar F32 streams after conversion. Every slot contributes to clip w.
    await scene.registerProgram(3, `
      @vertex fn main_vs(@builtin(vertex_index) i: u32,
        @location(0) a: f32, @location(1) b: f32, @location(2) c: f32, @location(3) d: f32,
        @location(4) e: f32, @location(5) f: f32, @location(6) g: f32, @location(7) h: f32
      ) -> @builtin(position) vec4f {
        let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3))[i];
        return vec4f(p, 0, a+b+c+d+e+f+g+h);
      }`, false);
    new Float32Array(data.buffer, 16, 24).fill(0.125);
    await readDraw(B, { vertex: 3, count: 8, blend: [4, 5, 1, 0, 1, 0] }); // MIN(red, blue), MAX(alpha)
    const regionDraw = (address, op) => readDraw(address, { region: [op, 5, address, 0, 0, 2, 1] });
    await regionDraw(0x3000, 6);
    await regionDraw(0x4000, 8);
    await submit(texel(0x3000, 1), red);
    await regionDraw(0x3000, 6);
    await readDraw(0x5000, { blend: [1, 1, 10, 0, 1, 0] }); // red * min(src.a, 1 - dst.a) = black
    const scaled = target(0x6000);
    scaled[15] = scaled[16] = 3;
    await submit(scaled, empty);
    await submit(texel(0x6000, 1), Uint8Array.of(255, 0, 0, 64));
    await scene.registerProgram(4, `
      @group(3) @binding(30) var image: texture_2d<f32>;
      @fragment fn main_fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
        if (any(textureDimensions(image) != vec2u(8192, 2))) { return vec4f(0, 1, 0, 1); }
        return textureLoad(image, vec2u(u32(p.x) + 1u, 1u), 0);
      }`, true);
    for (const op of [6, 8])
      await readDraw(0x7000, { fragment: 4, region: [op, 5, 0x6000, 1, 0, 4096, 1] });

    // GXS2 output for the surface fixture's stride 2052 position and
    // zero-stride color at offset 2048. Each becomes a compact vec4 stream.
    await scene.registerProgram(5, `
      struct Out { @builtin(position) p: vec4f, @location(0) color: vec4f };
      @vertex fn main_vs(@location(0) p: vec4f, @location(1) color: vec4f) -> Out {
        return Out(p, color);
      }`, false);
    await scene.registerProgram(6, `
      @fragment fn main_fs(@location(0) color: vec4f) -> @location(0) vec4f { return color; }`, true);
    new Float32Array(data.buffer, 16, 24).set([
      -1, -1, 0, 1, 3, -1, 0, 1, -1, 3, 0, 1,
      0, 1, 1, 1,
    ]);
    await readDraw(0x8000, { vertex: 5, fragment: 6,
      streams: [[16, 16, 48], [0, 64, 16]], attributes: [[0, 0, 0, 9, 4], [1, 1, 0, 9, 4]] });

    await scene.registerProgram(7, `
      struct Out { @builtin(position) p: vec4f, @location(0) color: vec4f };
      @vertex fn main_vs(@builtin(vertex_index) i: u32, @location(0) a: vec4u, @location(1) b: vec2i) -> Out {
        let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3))[i];
        let ok = all(a == vec4u(255, 128, 1, 254)) && all(b == vec2i(-32768, 32767));
        return Out(vec4f(p, 0, 1), select(vec4f(0), vec4f(1, 0, 1, 1), ok));
      }`, false);
    data.set([255, 128, 1, 254], 16);
    new Int16Array(data.buffer, 20, 2).set([-32768, 32767]);
    await readDraw(0x9000, { vertex: 7, fragment: 6, streams: [[0, 16, 8]],
      attributes: [[0, 0, 0, 0, 4], [1, 0, 4, 3, 2]] });
    new Uint32Array(data.buffer, 16, 4).set([255, 128, 1, 254]);
    new Int32Array(data.buffer, 32, 2).set([-32768, 32767]);
    await readDraw(0xa000, { vertex: 7, fragment: 6, streams: [[0, 16, 16], [0, 32, 8]],
      attributes: [[0, 0, 0, 10, 4], [1, 1, 0, 11, 2]] });
    await scene.registerProgram(8, `
      struct Out { @builtin(position) p: vec4f, @location(0) color: vec4f };
      @vertex fn main_vs(@builtin(vertex_index) i: u32, @location(0) half4: vec4u,
          @location(1) half2: vec2u, @location(2) bytes: vec4u) -> Out {
        let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3))[i];
        let ok = all(half4 == vec4u(0x3c00, 0xbc00, 0x8000, 0x7e01)) &&
          all(half2 == vec2u(0x4000, 0xc000)) && all(bytes == vec4u(255, 128, 1, 254));
        return Out(vec4f(p, 0, 1), select(vec4f(0), vec4f(1, 0, 1, 1), ok));
      }`, false);
    const halves = [0x3c00, 0xbc00, 0x8000, 0x7e01, 0x4000, 0xc000];
    const bytes = [255, 128, 1, 254];
    new Uint16Array(data.buffer, 16, 6).set(halves);
    data.set(bytes, 28);
    await readDraw(0xb000, { vertex: 8, fragment: 6, streams: [[0, 16, 16]],
      attributes: [[0, 0, 0, 2, 4], [1, 0, 8, 2, 2], [2, 0, 12, 0, 4]] });
    new Uint32Array(data.buffer, 16, 10).set([...halves, ...bytes]);
    await readDraw(0xc000, { vertex: 8, fragment: 6, streams: [[0, 16, 16], [0, 32, 8], [0, 40, 16]],
      attributes: [[0, 0, 0, 10, 4], [1, 1, 0, 10, 2], [2, 2, 0, 10, 4]] });
    const { blendFixtures } = await import('./fixtures.js');
    await scene.registerProgram(9, `
      @vertex fn main_vs(@location(0) pos: vec2f) -> @builtin(position) vec4f {
        return vec4f(pos, 0, 1);
      }`, false);
    const quads = new Uint8Array(1040);
    new Uint16Array(quads.buffer, 0, 12).set([0,1,2,2,1,3, 0,1,2,2,1,3]);
    new Float32Array(quads.buffer, 24, 8).set([-1,-1, 1,-1, -1,1, 1,1]);
    // Sweep all destination byte values in each channel, with distinct
    // permutations so a lane mix-up cannot hide behind grayscale inputs.
    const width = 256, initial = new Uint8Array(width * 4);
    for (let x = 0; x < width; ++x) initial.set([x, 255 - x, x ^ 85, (x * 37) & 255], x * 4);
    let id = 10;
    async function render(input) {
      const fs = id++, address = fs * 0x10000;
      await scene.registerProgram(fs, input, true);
      const start = target(address);
      start[4] = width;
      await submit(start, empty);
      await submit(new Uint32Array([MAGIC, 7, address, 0, 0, width, 1, 0, 0xffffffff]), initial);
      const words = new Uint32Array([MAGIC, ...start.slice(1, -1),
        2, 9, fs, 0, 0, 15, ...Array(19).fill(0), 0,
        1, 8, 24, 32, 1, 0, 0, 0, 9, 2, 2, 12, 0,
        0, 0, 0x43800000, 0x3f800000, 0, 0, width, 1, 256, 512, 768, 16, 1024, 16, 0, 4]);
      const before = scene.sceneStats();
      await scene.prepareScenePipelines(words);
      while (!scene.trySubmitScene(words, quads, empty, true)) await scene.waitForCapacity();
      let rgba;
      await scene.readTarget(address, width, 1, 4, mapped => { rgba = mapped.slice(0, width * 4); });
      await scene.waitForCapacity();
      const after = scene.sceneStats();
      return { rgba, copies: after.colorSnapshots - before.colorSnapshots, parts: after.drawParts - before.drawParts };
    }
    const comparisons = [];
    for (const [name, bytes, state] of blendFixtures()) {
      if (!state && name !== 'nonlinear') continue;
      const actual = await render(bytes), reference = await render({ reference: bytes });
      const mismatch = actual.rgba.findIndex((byte, i) => byte !== reference.rgba[i]);
      if (mismatch >= 0) throw new Error(`${name} byte ${mismatch}: ${actual.rgba[mismatch]} vs ${reference.rgba[mismatch]}`);
      if (reference.rgba.every((byte, i) => byte === initial[i])) throw new Error(`${name} did not draw`);
      comparisons.push({ name, state, copies: actual.copies, parts: actual.parts,
        referenceCopies: reference.copies, referenceParts: reference.parts });
    }
    const device = scene.sceneStats().device;
    return { first, second, busy, frames, surface, pixels, stats, frameSubmits, logs, device, comparisons };
  });
  assert.deepEqual(errors, []);
  for (const { name, state, copies, parts, referenceCopies, referenceParts } of result.comparisons) {
    assert.deepEqual([referenceCopies, referenceParts], [2, 2], name);
    assert.deepEqual([copies, parts], state ? [0, 0] : [2, 2], name);
    console.log('PASS:', name, '256 RGBA pixels match, snapshots', copies, 'parts', parts);
  }
  assert.equal(result.first, true);
  assert.equal(result.second, true);
  assert.equal(result.busy, false);
  const A = [255, 0, 0, 255, 0, 255, 0, 255], B = [0, 0, 255, 255, 255, 255, 0, 255];
  assert.deepEqual(result.frames.slice(0, 3).map(f => f.pixels), [A, B, A], 'both partial updates persist across alternating presents');
  const red = [255, 0, 0, 255, 255, 0, 0, 255], blue = [0, 0, 255, 255, 0, 0, 255, 255];
  assert.equal(result.frameSubmits, 1, 'nine scenes plus presentation and readback');
  assert.deepEqual(result.frames.slice(3).map(f => f.pixels), [red, blue, red], 'rewriting unit 15 preserves the earlier draw');
  assert.deepEqual(result.surface, A);
  const black = [0, 0, 0, 255, 0, 0, 0, 255];
  assert.equal(result.device, 'active');
  const magenta = [255, 0, 255, 255, 255, 0, 255, 255];
  assert.deepEqual(result.pixels, [black, Array(8).fill(0), black, red, black,
    [255, 0, 0, 64, 0, 0, 0, 0], [255, 0, 0, 255, 0, 0, 0, 255],
    [0, 255, 255, 255, 0, 255, 255, 255], magenta, magenta, magenta, magenta]);
  console.log('PASS: direct and expanded raw half4, half2 and U8x4 preserve unsigned lanes');
  console.log('PASS: U8x4/S16x2 and expanded uint32x4/sint32x2 integer inputs');
  console.log('PASS: compact position and constant color streams for oversized vertex layouts');
  console.log('PASS: saturated ADD, scaled region coverage and padding, active WebGPU device');
  console.log('PASS: eight vertex buffers, MIN/MAX blending, first-pass REGION/REGION_OPAQUE and subsequent copy');
  assert.equal(result.stats.scenes, 6);
  assert.equal(result.stats.presents, 3);
  assert.equal(result.stats.submitSerial, 6, 'two hazard flushes + three combined blit/readbacks + one surface read');
  assert.equal(result.stats.peakInFlight, 1);
  assert.equal(result.stats.droppedScenes, 0);
  assert.equal(result.stats.presentFailures, 0);
  assert(!result.logs.some(line => /validation|failed|queue error/i.test(line)), result.logs.join('\n'));
  console.log('PASS: nine indexed scenes plus presentation in one submit, unit 15 rewrite ordering');
  console.log('PASS: bounded WebGPU, persistent partial updates, alternating targets, presentation and surface readback');
  console.log(JSON.stringify(result.stats));
} finally {
  await browser?.close();
  server.close();
}
