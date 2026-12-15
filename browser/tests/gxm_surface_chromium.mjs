// End-to-end GXM color surfaces in real Chromium: the genuine VitaSDK fixture
// (vita_gxm_surface_fixture, target vita3k_vita_gxm_surface_fixture) runs as
// an app on the retail-app path, once with surface sync (it also checks the
// surfaces' tiled and Morton bytes in guest memory: exit 100) and once
// without (every check reads the GPU through transfers: exit 101). Any other
// exit code names the failed check in its main.c.
//
// Usage (from the repository root, after building vita3k_web_jit and the fixture):
//   PLAYWRIGHT_MODULE_URL=file://$PWD/build/playwright/node_modules/playwright/index.mjs \
//     node browser/tests/gxm_surface_chromium.mjs
// GXM_SURFACE_FIXTURE overrides the fixture eboot (default: the web64 build's);
// GXM_SURFACE_MT_FIXTURE overrides its threaded sibling eboot-mt.bin.
// PLAYWRIGHT_CHROMIUM_EXECUTABLE and GXM_RUNTIME_DIST pass through.
import { spawn } from 'node:child_process';
import { copyFile, mkdir, mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import assert from 'node:assert/strict';

const params = new URLSearchParams(process.env.LIMBO_WORKER_PARAMS);
params.set('geomStats', '1');
params.set('scale', '2');
const threaded = params.get('threads') === '1';
const asyncScenes = threaded && params.get('asyncScene') !== '0';
const fixture = resolve(process.env.GXM_SURFACE_FIXTURE
  || 'build/web64/browser/tests/vita_gxm_surface_fixture/eboot.bin');
const binary = asyncScenes ? process.env.GXM_SURFACE_MT_FIXTURE || join(dirname(fixture), 'eboot-mt.bin') : fixture;
const title = 'GXMSURF01';
const stage = await mkdtemp(join(tmpdir(), 'gxm-surface-'));
try {
  await mkdir(join(stage, 'ux0/app', title), { recursive: true });
  await copyFile(binary, join(stage, 'ux0/app', title, 'eboot.bin'));
  for (const [surfaceSync, exitCode] of [['1', 100], ['0', 101]]) {
    const log = join(stage, `worker-${surfaceSync}.log`);
    const child = spawn(process.execPath, ['browser/tests/limbo_app_chromium.mjs'], {
      env: { ...process.env, LIMBO_WORKER_PARAMS: params.toString(), LIMBO_STAGE: stage, LIMBO_TITLE: title, LIMBO_SURFACE_SYNC: surfaceSync,
        // The guest checks sceMsgDialogClose itself. An injected button races it on pthreads.
        LIMBO_GXM_TRACE: '0', LIMBO_GXM_TRACE_LINES: '4000', LIMBO_DIALOG: 'none', LIMBO_DEADLINE_MS: '90000', LIMBO_MAX_FRAMES: '0', LIMBO_FRAME_OUT: join(stage, 'frame'), LIMBO_LOG_OUT: log },
      stdio: ['ignore', 'pipe', 'pipe'] });
    let output = '';
    child.stdout.on('data', (chunk) => { output += chunk; });
    child.stderr.on('data', (chunk) => { output += chunk; });
    const code = await new Promise((done) => child.on('exit', done));
    // The report is the harness's first top-level JSON object.
    const start = output.indexOf('{\n'), end = output.indexOf('\n}', start);
    assert.ok(start >= 0 && end > start, output.slice(-3000));
    const report = JSON.parse(output.slice(start, end + 2));
    const logs = await readFile(log, 'utf8');
    assert.deepEqual(report.exit, { exitCode, ok: true },
      `surface sync ${surfaceSync}: fixture exit (see main.c)\n${logs.split('\n').slice(-60).join('\n')}`);
    assert.equal(code, 0, output.slice(-3000));
    assert(logs.includes(`threaded=${threaded} `), 'requested runtime must actually run');
    assert.equal(report.memory, params.get('memory') === 'w32' ? 'wasm32-sparse' : 'wasm64-direct');
    assert.equal(report.framesPresented, 2);
    let checksum = 5381;
    for (let i = 0; i < 480 * 272; ++i)
      for (const byte of i ? [0, 255, 255, 255] : [255, 255, 0, 255])
        checksum = ((checksum * 33) ^ byte) >>> 0;
    assert.equal(report.firstFrame.checksum, checksum, 'GPU presentation after a one-pixel fill');
    const frame = report.lastFrame;
    assert.deepEqual([frame.width, frame.height, frame.mean], [480, 272, 170]);
    assert.equal(frame.head, Array(16).fill('ff ff 00 ff').join(' '), 'CPU pixels after GXM termination');
    assert.deepEqual(report.gxmSkips, [], 'no draw may be skipped');
    assert.deepEqual(report.gxmFailures, []);
    // Between a transfer and the next render pass or transfer, every
    // read_target belongs to that transfer, even if submission suspended.
    const transfers = logs.split('[gxm-trace] transfer ').slice(1).map(block => {
      const [, size, from] = /^(\d+x\d+) bpp=\d+ from=(\w+)/.exec(block);
      const reads = block.split('[gxm-trace] pass target=')[0].match(/\[gxm-trace\] read_target /g)?.length ?? 0;
      return { size, from, reads };
    });
    const reuse = transfers.findIndex(t => t.size === '64x63');
    assert.ok(reuse >= 2);
    const base = transfers[reuse].from;
    assert.equal(transfers[reuse - 2].from, base);
    assert.equal(transfers[reuse - 2].reads, 0, 'all four pages overwritten');
    assert.equal(transfers[reuse + 1].from, base);
    assert.equal(transfers[reuse + 1].reads, surfaceSync === '1' ? 0 : 1, 'one page overwritten');
    if (surfaceSync === '0') {
      const screenRead = transfers.at(-3);
      assert.equal(screenRead.size, '64x1');
      assert.equal(screenRead.from, base);
      assert.equal(screenRead.reads, 0, 'full screen guest overwrite requires no readback');
    }
    const constants = logs.match(/converted from fmt=9 to fmt=9 x4 stride=0 bytes=16 /g);
    assert.equal(constants?.length, 3, 'one vec4 per constant color for the wide quad and both sparse points');
    const scenes = [...logs.matchAll(/submit draws=(\d+) buffer=(\d+) vb_bytes=(\d+) converted_vb_bytes=(\d+)/g)]
      .map(([, draws, bytes, direct, converted]) => ({ draws: +draws, bytes: +bytes, direct: +direct, converted: +converted }));
    const sceneCost = (index) => {
      const current = scenes[index], previous = scenes[index - 1];
      assert.ok(current && previous, 'missing scene trace');
      return { direct: current.direct - previous.direct, converted: current.converted - previous.converted };
    };
    const dense = scenes.findIndex(scene => scene.draws === 129);
    assert.deepEqual(sceneCost(dense), { direct: 4 * 32 + 3 * 4, converted: 48 }, '128 draws share one high-index span');
    const overlap = scenes.findIndex((scene, i) => i > dense && scene.draws === 4);
    assert.deepEqual(sceneCost(overlap), { direct: 5 * 32 + 4, converted: 4 * 48 }, 'four rebased streams share one union');
    const sparse = scenes.findIndex(scene => scene.draws === 128);
    assert.deepEqual(sceneCost(sparse), { direct: 128 * 3 * 4, converted: 128 * 3 * 16 });
    assert.ok(scenes[sparse].bytes < 16 * 1024, 'sparse scene including indices and uniforms');
    const directSparse = scenes.findLastIndex(scene => scene.draws === 2);
    assert.deepEqual(sceneCost(directSparse), { direct: (3 + 4) * 32, converted: 0 },
      'three gathered vertices and one dense quad survive mid-scene program reuse');
    assert.ok(scenes[directSparse].bytes < 2048, 'direct sparse scene including indices and uniforms');
    const converted = Number([...logs.matchAll(/\[gxm\] scene_ms=.* converted_vb_bytes=(\d+)/g)].at(-1)?.[1]);
    const totals = [...logs.matchAll(/vb_bytes=(\d+) converted_vb_bytes=(\d+) ib_bytes=(\d+)/g)].at(-1);
    for (const [i, name] of ['direct_vb', 'converted_vb', 'ib'].entries()) {
      const stats = logs.split('clean_geom_ratio ' + name + '=').at(-1).match(/^[^\n]* total=(\d+)/);
      assert.equal(stats?.[1], totals[i + 1], name + ' includes all gathered uploads');
    }
    // Seven packed quad attributes, one wide position, three constant colors.
    const otherBytes = (7 * 4 + 4 + 3) * 16;
    assert.equal(converted, otherBytes + 48 * (1 + 4 + 128 + Number(asyncScenes)));
    assert.doesNotMatch(logs, /\[gxm-note\]/, 'every texture over a surface must sample it');
    assert.doesNotMatch(logs, /sceCommonDialogUpdate.*(unimplemented|not implemented)/i);
    console.log(`threaded=${threaded} surface sync ${surfaceSync}: exit ${report.exit.exitCode}, CPU frame OK, converted=${converted}, dense=${sceneCost(dense).converted}, overlap=${sceneCost(overlap).direct}, sparse=${scenes[sparse].bytes} B, direct sparse=${scenes[directSparse].bytes} B`);
  }
} finally {
  await rm(stage, { recursive: true, force: true });
}
