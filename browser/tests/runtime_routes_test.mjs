import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';

function write(file, content, time = 2) {
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, content);
  utimesSync(file, time, time);
}

for (const variant of ['web64', 'web64-mt', 'web32']) {
  test(`${variant} checks only its configured dist and resolves symbols by Wasm bytes`, async t => {
    const root = mkdtempSync(join(tmpdir(), 'vita3k-routes-'));
    const previous = process.env.GXM_RUNTIME_DIST;
    t.after(() => {
      if (previous === undefined) delete process.env.GXM_RUNTIME_DIST;
      else process.env.GXM_RUNTIME_DIST = previous;
      rmSync(root, { recursive: true });
    });
    const wasm64 = variant !== 'web32';
    const name = variant === 'web64-mt' ? 'vita3k_web_jit_mt' : 'vita3k_web_jit';
    const dist = join(root, wasm64 ? 'web32' : 'web64', 'dist');
    const staged = join(dist, wasm64 ? 'wasm64' : '', name);
    const build = join(root, variant);
    const built = join(build, 'browser', name);
    const configure = path => write(join(build, 'CMakeCache.txt'), `VITA3K_WEB_DIST:PATH=${path}\n`);
    process.env.GXM_RUNTIME_DIST = dist;
    const load = stage => import(`./runtime_routes.mjs?${variant}-${stage}`);
    write(join(dist, 'shaders/gxp_compiler.mjs'), '');
    write(staged + '.wasm', 'deployed');
    write(staged + '.js', 'glue');
    write(built + '.js.symbols', '1:someFunction');
    configure(join(build, 'other-dist'));
    for (const time of [1, 3]) {
      write(built + '.wasm', 'unrelated', time);
      write(built + '.js', 'different glue', time);
      const routes = await load(time);
      assert.equal(routes.runtimeBuildFile(name + '.js.symbols', wasm64), null);
      assert.equal((await routes.readRuntimeFile(wasm64 ? `/wasm64/${name}.wasm` : `/${name}.wasm`)).content.toString(), 'deployed');
    }
    configure(dist);
    await assert.rejects(load('stale'), /differs from the newer .*\.wasm/);
    write(built + '.wasm', 'deployed', 3);
    await assert.rejects(load('stale-js'), /differs from the newer .*\.js/);
    write(built + '.js', 'glue', 3);
    const routes = await load('matching');
    assert.equal(routes.runtimeBuildFile(name + '.js.symbols', wasm64), built + '.js.symbols');
  });
}
